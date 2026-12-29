#lang racket/base

;; raco review does surface-level linting without macro expansion, so it
;; cannot see that every `contract-out` entry below re-exports an imported
;; identifier — it would report each as "provided but not defined".  This is
;; a pure re-export facade with nothing else to lint.
#|review: ignore|#

;; Facade for the safe, contracted FFI layer.  `(require xgboost/foreign)`
;; exposes the full low-level surface; all implementation lives in
;; foreign/*.  Handles are returned as `dmatrix` / `booster` wrapper structs
;; whose underlying C handles are GC-reclaimed.
;;
;; `(require (submod xgboost/foreign unsafe))` additionally exposes the
;; explicit-free helpers `dmatrix-free!` / `booster-free!` and the entry
;; points that take raw array-interface JSON — see the `unsafe` submodule
;; below.
;;
;; Contracts are applied here, at the facade boundary, so this file is the
;; single authoritative description of the public surface.

(require (except-in ffi/unsafe ->)
         ffi/vector
         racket/contract
         syntax/parse/define
         "foreign/structs.rkt"
         "foreign/global.rkt"
         "foreign/dmatrix/create.rkt"
         "foreign/dmatrix/metadata.rkt"
         "foreign/dmatrix/ops.rkt"
         "foreign/booster/core.rkt"
         "foreign/booster/predict.rkt"
         "foreign/booster/persist.rkt"
         (only-in "foreign/booster/output-widths.rkt" booster-save-json-config)
         "foreign/booster/inspect.rkt"
         "foreign/booster/slice-contract.rkt")

(define output/c
  (or/c 'value 'margin 'contribs 'approx-contribs 'interactions 'leaf))

(define uint64? (integer-in 0 (sub1 (expt 2 64))))
(define iteration-range/c (cons/c uint64? uint64?))

(define (sparse-lengths-agree indices data)
  (define n-indices (u32vector-length indices))
  (define n-data (f32vector-length data))
  (or (= n-indices n-data)
      (format "indices has length ~a, but data has length ~a" n-indices n-data)))

(define (margin-fits-rows margin nrow)
  (define len (and (f32vector? margin) (f32vector-length margin)))
  (or (not len)
      (if (zero? nrow)
          (zero? len)
          (and (positive? len) (zero? (remainder len nrow))))
      (format "base_margin has length ~a, but there are ~a rows" len nrow)))

(define-syntax-parse-rule (create-from-sparse/c size:id)
  (->i ([indptr u64vector?] [indices u32vector?] [data f32vector?] [size exact-positive-integer?])
       ([missing real?])
       #:pre/desc (indices data) (sparse-lengths-agree indices data)
       [result dmatrix?]))

;; `rows`, the number of rows, may use every `arg`.
(define-syntax-parse-rule (predict-in-place/c ([arg:id arg/c:expr] ...)
                                              #:rows rows:expr
                                              precondition ...)
  (->i ([booster booster?] [arg arg/c] ...)
       (#:missing [missing real?]
        #:output [output output/c]
        #:iteration-range [iteration-range iteration-range/c]
        #:base-margin [margin (or/c #f f32vector?)])
       precondition ...
       #:pre/desc (arg ... margin) (margin-fits-rows margin rows)
       (values [predictions f32vector?] [shape (listof exact-nonnegative-integer?)])))

(provide
 (contract-out
  [xgboost-version (-> string?)]
  [xgboost-build-info (-> string?)]
  [xgboost-get-global-config (-> string?)]
  [xgboost-set-global-config! (-> string? void?)]
  [xgboost-register-log-callback! (-> (or/c #f (-> string? any/c)) void?)]
  [dmatrix? (-> any/c boolean?)]
  [dmatrix-create-from-mat
   (->* (f32vector? exact-nonnegative-integer? exact-nonnegative-integer?)
        (real?)
        dmatrix?)]
  [dmatrix-create-from-uri (-> string? dmatrix?)]
  [dmatrix-create-from-dense
   (->* (f32vector? exact-positive-integer? exact-positive-integer?)
        (real?)
        dmatrix?)]
  [dmatrix-create-from-csr (create-from-sparse/c ncol)]
  [dmatrix-create-from-csc (create-from-sparse/c nrow)]
  [dmatrix-create-from-columnar
   (->* ((listof f32vector?))
        (real?)
        dmatrix?)]
  [dmatrix-slice
   (->* (dmatrix? (or/c s32vector?
                         (listof exact-nonnegative-integer?)
                         (vectorof exact-nonnegative-integer?)))
        (#:allow-groups? any/c)
        dmatrix?)]
  [dmatrix-set-float-info! (-> dmatrix? string? f32vector? void?)]
  [dmatrix-set-uint-info! (-> dmatrix? string? u32vector? void?)]
  [dmatrix-set-feature-info! (-> dmatrix? string? (listof string?) void?)]
  [dmatrix-nrow (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix-ncol (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix-get-float-info (-> dmatrix? string? f32vector?)]
  [dmatrix-get-uint-info (-> dmatrix? string? u32vector?)]
  [dmatrix-get-feature-info (-> dmatrix? string? (listof string?))]
  [dmatrix-num-non-missing (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix->list (-> dmatrix? (listof (listof real?)))]
  [dmatrix-save-binary! (->* (dmatrix? path-string?) (#:silent? any/c) void?)]
  [dmatrix-get-quantile-cut
   (->* (dmatrix?) (string?)
        (values u64vector? f32vector?))]
  [dmatrix-show (->* (dmatrix?) (output-port?) void?)]
  [booster? (-> any/c boolean?)]
  [booster-create (->* () ((listof dmatrix?)) booster?)]
  [booster-reset! (-> booster? void?)]
  [booster-slice booster-slice/c]
  [booster-boosted-rounds (-> booster? exact-nonnegative-integer?)]
  [booster-num-feature (-> booster? exact-nonnegative-integer?)]
  [booster-set-param! (-> booster? string? string? void?)]
  [booster-set-params! (-> booster? (listof (cons/c string? string?)) void?)]
  [booster-update-one-iter! (-> booster? exact-integer? dmatrix? void?)]
  [booster-train-one-iter! (-> booster? exact-integer? dmatrix? f32vector? f32vector? void?)]
  [booster-predict
   (->* (booster? dmatrix?)
        (#:output output/c
         #:iteration-range iteration-range/c
         #:training? any/c)
        (values f32vector? (listof exact-nonnegative-integer?)))]
  [booster-predict-from-dense
   (predict-in-place/c ([data f32vector?]
                        [nrow exact-positive-integer?]
                        [ncol exact-positive-integer?])
                       #:rows nrow)]
  [booster-predict-from-csr
   (predict-in-place/c ([indptr u64vector?]
                        [indices u32vector?]
                        [data f32vector?]
                        [ncol exact-positive-integer?])
                       #:rows (max 0 (sub1 (u64vector-length indptr)))
                       #:pre/desc (indices data) (sparse-lengths-agree indices data))]
  [booster-predict-from-columnar
   (predict-in-place/c ([columns (non-empty-listof f32vector?)])
                       #:rows (f32vector-length (car columns)))]
  [booster-save-model! (-> booster? path-string? void?)]
  [booster-load-model! (-> booster? path-string? void?)]
  [booster-save-model-to-bytes
   (->* (booster?) (#:format (or/c "json" "ubj")) bytes?)]
  [booster-load-model-from-bytes! (-> booster? bytes? void?)]
  [booster-serialize-to-bytes (-> booster? bytes?)]
  [booster-unserialize-from-bytes! (-> booster? bytes? void?)]
  [booster-save-json-config (-> booster? string?)]
  [booster-load-json-config! (-> booster? string? void?)]
  [booster-set-attr! (-> booster? string? string? void?)]
  [booster-delete-attr! (-> booster? string? void?)]
  [booster-get-attr (-> booster? string? (or/c #f string?))]
  [booster-get-attr-names (-> booster? (listof string?))]
  [booster-set-feature-info! (-> booster? string? (listof string?) void?)]
  [booster-get-feature-info (-> booster? string? (listof string?))]
  [booster-dump-model
   (->* (booster?)
        (#:format (or/c "text" "json" "dot")
         #:with-stats? any/c)
        (listof string?))]
  [booster-dump-model-with-features
   (->* (booster? (listof string?) (listof string?))
        (#:format (or/c "text" "json" "dot")
         #:with-stats? any/c)
        (listof string?))]
  [booster-feature-score
   (->* (booster?)
        (#:importance-type string?
         #:feature-names (or/c #f (listof string?))
         #:config (or/c #f string?))
        hash?)]
  [booster-eval-one-iter
   (-> booster? exact-integer?
       (listof (cons/c string? dmatrix?))
       string?)]
  [parse-eval-line (-> string? (hash/c string? real?))]
  [dmatrix-handle (-> dmatrix? cpointer?)]
  [dmatrix-rows (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix-cols (-> dmatrix? exact-nonnegative-integer?)]
  [booster-handle (-> booster? cpointer?)]
  [booster-cache (-> booster? (listof dmatrix?))]))

;; Explicit frees, and entry points that trust the address a JSON string names.
(module+ unsafe
  (require (except-in ffi/unsafe ->)
           ffi/vector
           racket/contract
           (only-in "foreign/array-interface.rkt"
                    array-interface->f32vector
                    array-interface->u64vector)
           (only-in "foreign/dmatrix/create.rkt"
                    dmatrix-create-from-columnar-array-interface
                    dmatrix-create-from-dense-array-interface)
           (only-in "foreign/dmatrix/metadata.rkt"
                    dmatrix-set-info-from-interface!)
           (only-in "foreign/structs.rkt"
                    dmatrix? booster? dmatrix-free! booster-free!))
  (provide (contract-out
            [dmatrix-free! (-> dmatrix? void?)]
            [booster-free! (-> booster? void?)]
            [dmatrix-create-from-dense-array-interface
             (->* (string?) (string?) dmatrix?)]
            [dmatrix-create-from-columnar-array-interface
             (->* (string?) (string?) dmatrix?)]
            [dmatrix-set-info-from-interface! (-> dmatrix? string? string? void?)]
            [array-interface->u64vector (-> string? u64vector?)]
            [array-interface->f32vector (-> string? f32vector?)])))
