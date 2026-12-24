#lang racket/base

;; raco review does surface-level linting without macro expansion, so it
;; cannot see that every `contract-out` entry below re-exports an imported
;; identifier — it would report each as "provided but not defined".  This is
;; a pure re-export facade with nothing else to lint.
#|review: ignore|#

;; Facade for the high-level XGBoost API.  `(require xgboost)` exposes the
;; ergonomic surface for ordinary Racket data; all implementation lives in
;; core/*.  DMatrix and Booster are the `dmatrix` / `booster` wrapper structs
;; from the foreign layer — their C handles are GC-reclaimed, so user code
;; never frees them.
;;
;; Contracts are applied here, at the facade boundary, so this file is the
;; single authoritative description of the public surface.

(require (only-in ffi/vector
                  f32vector-length
                  f32vector?
                  s32vector?
                  u32vector-length
                  u32vector?
                  u64vector-length)
         racket/contract
         syntax/parse/define
         ;; Wrapper-struct predicates and accessors come straight from the
         ;; foreign layer; re-exported so users see one consistent surface
         ;; regardless of which entry point they require.
         (only-in "foreign.rkt"
                  dmatrix? dmatrix-get-uint-info dmatrix-rows dmatrix-cols
                  booster? booster-cache)
         (only-in polars dataframe? series?)
         "core/booster.rkt"
         "core/dmatrix.rkt"
         "core/global.rkt"
         "core/input-contracts.rkt"
         (only-in "core/input.rkt" dataframe-column->f32vector series->f32vector)
         "core/persist.rkt"
         "core/predict.rkt"
         "core/train.rkt")

;; In `->i`, an argument is named after its keyword: a violation then reads "in:
;; the #:labels argument of dmatrix".

;; The contract of a constructor from the buffers `arg ...`, which describe a
;; matrix of `rows` rows and `width` columns.
(define-syntax-parse-rule (buffers->dmatrix/c name:id ([arg:id contract:expr] ...)
                                              #:rows rows:expr
                                              #:width width:expr)
  (rename-contract
   (->i ([arg contract] ...)
        (#:missing [|#:missing| missing/c]
         #:labels [|#:labels| (arg ...) (row-values/c (source #f rows))]
         #:weights [|#:weights| (arg ... |#:group| |#:qid|)
                                (weights/c (source #f rows) #:group |#:group| #:qid |#:qid|)]
         #:base-margin [|#:base-margin| (arg ...) (base-margin/c (source #f rows))]
         #:group [|#:group| (arg ...) (group/c (source #f rows))]
         #:qid [|#:qid| (arg ...) (row-values/c (source #f rows) #:ids? #t)]
         #:label-lower-bound [|#:label-lower-bound| (arg ...) (row-values/c (source #f rows))]
         #:label-upper-bound [|#:label-upper-bound| (arg ...) (row-values/c (source #f rows))]
         #:feature-names [|#:feature-names| (feature-names/c)]
         #:feature-types [|#:feature-types| (feature-types/c)]
         #:feature-weights [|#:feature-weights| feature-weights/c])
        #:pre/desc (arg ... |#:group| |#:qid|
                       |#:feature-names| |#:feature-types| |#:feature-weights|)
        (matrix-agrees width
                       #:group |#:group|
                       #:qid |#:qid|
                       #:feature-names |#:feature-names|
                       #:feature-types |#:feature-types|
                       #:feature-weights |#:feature-weights|)
        [result dmatrix?])
   'name))

(define-syntax-parse-rule (setter/c name:id (dm:id xs:id) contract:expr)
  (rename-contract (->i ([dm dmatrix?] [xs (dm) contract]) [result void?]) 'name))

(define (rows-of dm)
  (source #f (dmatrix-rows dm)))

(define (weights-of/c dm)
  (define group-ptr (u32vector-length (dmatrix-get-uint-info dm "group_ptr")))
  (weights/c (rows-of dm) #:groups (and (positive? group-ptr) (sub1 group-ptr))))

(define predictions/c (or/c (listof real?) f32vector?))
(define inplace-output/c (or/c 'value 'margin))
(define output/c
  (or/c 'value 'margin 'contribs 'approx-contribs 'interactions 'approx-interactions 'leaf))

(provide
 (contract-out
  [xgboost-version (-> string?)]
  [xgboost-build-info (-> string?)]
  [xgboost-global-config (-> string?)]
  [xgboost-set-global-config! (-> string? void?)]
  [xgboost-register-log-callback! (-> (or/c #f (-> string? any/c)) void?)]
  [dmatrix
   (rename-contract
    (->i ([X data/c])
         (#:ncol [|#:ncol| (X) (ncol/c X)]
          #:columns [|#:columns| (X) (columns/c X)]
          #:missing [|#:missing| missing/c]
          #:labels [|#:labels| (X |#:ncol|) (row-values/c (data-source X |#:ncol|))]
          #:weights [|#:weights| (X |#:ncol| |#:group| |#:qid|)
                                 (weights/c (data-source X |#:ncol|)
                                            #:group |#:group|
                                            #:qid |#:qid|)]
          #:base-margin [|#:base-margin| (X |#:ncol|) (base-margin/c (data-source X |#:ncol|))]
          #:group [|#:group| (X |#:ncol|) (group/c (data-source X |#:ncol|))]
          #:qid [|#:qid| (X |#:ncol|) (row-values/c (data-source X |#:ncol|) #:ids? #t)]
          #:label-lower-bound [|#:label-lower-bound| (X |#:ncol|)
                                                     (row-values/c (data-source X |#:ncol|))]
          #:label-upper-bound [|#:label-upper-bound| (X |#:ncol|)
                                                     (row-values/c (data-source X |#:ncol|))]
          #:feature-names [|#:feature-names| (feature-names/c)]
          #:feature-types [|#:feature-types| (feature-types/c)]
          #:feature-weights [|#:feature-weights| feature-weights/c])
         #:pre/desc (X |#:ncol| |#:columns| |#:labels| |#:weights| |#:base-margin| |#:group| |#:qid|
                       |#:label-lower-bound| |#:label-upper-bound|
                       |#:feature-names| |#:feature-types| |#:feature-weights|)
         (input-agrees X |#:ncol| |#:columns|
                       #:named `(("#:labels" . ,|#:labels|)
                                 ("#:weights" . ,|#:weights|)
                                 ("#:base-margin" . ,|#:base-margin|)
                                 ("#:qid" . ,|#:qid|)
                                 ("#:label-lower-bound" . ,|#:label-lower-bound|)
                                 ("#:label-upper-bound" . ,|#:label-upper-bound|))
                       #:group |#:group|
                       #:qid |#:qid|
                       #:feature-names |#:feature-names|
                       #:feature-types |#:feature-types|
                       #:feature-weights |#:feature-weights|)
         [result dmatrix?])
    'dmatrix)]
  [csr->dmatrix
   (buffers->dmatrix/c csr->dmatrix
                       ([indptr indptr/c] [indices u32vector?] [values f32vector?]
                        [ncol exact-positive-integer?])
                       #:rows (sub1 (u64vector-length indptr))
                       #:width ncol)]
  [csc->dmatrix
   (buffers->dmatrix/c csc->dmatrix
                       ([indptr indptr/c] [indices u32vector?] [values f32vector?]
                        [nrow exact-nonnegative-integer?])
                       #:rows nrow
                       #:width (sub1 (u64vector-length indptr)))]
  [columns->dmatrix
   (buffers->dmatrix/c columns->dmatrix
                       ([columns f32-columns/c])
                       #:rows (f32vector-length (car columns))
                       #:width (length columns))]
  [uri->dmatrix
   (->* (path-string?) (#:format (or/c #f "libsvm" "csv") #:silent? any/c) dmatrix?)]
  [series->f32vector (-> series? f32vector?)]
  [dataframe-column->f32vector
   (-> dataframe? (or/c string? exact-nonnegative-integer?) f32vector?)]
  [dmatrix-rows (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix-cols (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix->list (-> dmatrix? (listof (listof real?)))]
  [dmatrix-show (->* (dmatrix?) (output-port?) void?)]
  [dmatrix-slice
   (->* (dmatrix? (or/c list? vector? s32vector?))
        (#:allow-groups? any/c)
        dmatrix?)]
  [dmatrix-save-binary!
   (->* (dmatrix? path-string?) (#:silent? any/c) void?)]
  [dmatrix-set-label! (setter/c dmatrix-set-label! (dm xs) (row-values/c (rows-of dm)))]
  [dmatrix-set-weight! (setter/c dmatrix-set-weight! (dm xs) (weights-of/c dm))]
  [dmatrix-set-base-margin!
   (setter/c dmatrix-set-base-margin! (dm xs) (base-margin/c (rows-of dm)))]
  [dmatrix-set-label-lower-bound!
   (setter/c dmatrix-set-label-lower-bound! (dm xs) (row-values/c (rows-of dm)))]
  [dmatrix-set-label-upper-bound!
   (setter/c dmatrix-set-label-upper-bound! (dm xs) (row-values/c (rows-of dm)))]
  [dmatrix-set-group! (setter/c dmatrix-set-group! (dm sizes) (group/c (rows-of dm)))]
  [dmatrix-set-feature-names!
   (setter/c dmatrix-set-feature-names! (dm names) (feature-names/c (dmatrix-cols dm)))]
  [dmatrix-set-feature-types!
   (setter/c dmatrix-set-feature-types! (dm types) (feature-types/c (dmatrix-cols dm)))]
  [dmatrix-label (-> dmatrix? (listof real?))]
  [dmatrix-weight (-> dmatrix? (listof real?))]
  [dmatrix-base-margin (-> dmatrix? (listof real?))]
  [dmatrix-group-ptr (-> dmatrix? (listof exact-nonnegative-integer?))]
  [dmatrix-feature-names (-> dmatrix? (listof string?))]
  [dmatrix-feature-types (-> dmatrix? (listof string?))]
  [dmatrix-quantile-cut
   (-> dmatrix? (values (listof exact-nonnegative-integer?) f32vector?))]
  [booster-num-feature (-> booster? exact-nonnegative-integer?)]
  [booster-boosted-rounds (-> booster? exact-nonnegative-integer?)]
  [booster-reset! (-> booster? void?)]
  [booster-slice
   (->* (booster? exact-integer? exact-integer?)
        (exact-positive-integer?)
        booster?)]
  [booster-set-attr! (-> booster? string? string? void?)]
  [booster-attr (-> booster? string? (or/c #f string?))]
  [booster-attr-names (-> booster? (listof string?))]
  [booster-delete-attr! (-> booster? string? void?)]
  [booster-set-feature-names! (-> booster? (listof string?) void?)]
  [booster-set-feature-types! (-> booster? (listof string?) void?)]
  [booster-feature-names (-> booster? (listof string?))]
  [booster-feature-types (-> booster? (listof string?))]
  [booster-config (-> booster? string?)]
  [booster-set-config! (-> booster? string? void?)]
  [booster-dump
   (->* (booster?)
        (#:format (or/c "text" "json" "dot")
         #:with-stats? any/c
         #:feature-names (or/c #f (listof string?))
         #:feature-types (or/c #f (listof string?)))
        (listof string?))]
  [booster-feature-score
   (->* (booster?)
        (#:importance-type string?
         #:feature-names (or/c #f (listof string?))
         #:config (or/c #f string?))
        (hash/c symbol? any/c))]
  [inplace-predict
   (rename-contract
    (->i ([b booster?] [X data/c])
         (#:ncol [|#:ncol| (X) (ncol/c X)]
          #:columns [|#:columns| (X) (columns/c X)]
          #:missing [|#:missing| missing/c]
          #:validate-features? [|#:validate-features?| any/c]
          #:output [|#:output| inplace-output/c]
          #:iteration-end [|#:iteration-end| exact-nonnegative-integer?]
          #:as [|#:as| (or/c 'list 'f32vector)])
         #:pre/desc (X |#:ncol| |#:columns|) (input-agrees X |#:ncol| |#:columns|)
         [result predictions/c])
    'inplace-predict)]
  [inplace-predict-csr
   (->* (booster? indptr/c u32vector? f32vector? exact-positive-integer?)
        (#:missing missing/c
         #:output inplace-output/c
         #:iteration-end exact-nonnegative-integer?
         #:as (or/c 'list 'f32vector))
        predictions/c)]
  [inplace-predict-columns
   (rename-contract
    (->i ([b booster?] [columns f32-columns/c])
         (#:missing [|#:missing| missing/c]
          #:output [|#:output| inplace-output/c]
          #:iteration-end [|#:iteration-end| exact-nonnegative-integer?]
          #:as [|#:as| (or/c 'list 'f32vector)])
         [result predictions/c])
    'inplace-predict-columns)]
  [train
   (rename-contract
    (->i ([X data-or-dmatrix/c])
         (#:labels [|#:labels| (X |#:ncol|)
                               (raw-only/c X (row-values/c (data-source X |#:ncol|)))]
          #:weights [|#:weights| (X |#:ncol|)
                                 (raw-only/c X (row-values/c (data-source X |#:ncol|)))]
          #:columns [|#:columns| (X) (raw-only/c X (columns/c X))]
          #:ncol [|#:ncol| (X) (raw-only/c X (ncol/c X))]
          #:missing [|#:missing| (X) (raw-only/c X missing/c)]
          #:evals [|#:evals| (X |#:labels| |#:weights| |#:columns|)
                             (evals/c X |#:labels| |#:weights| |#:columns|)]
          #:params [|#:params| params/c]
          #:rounds [|#:rounds| exact-nonnegative-integer?]
          #:objective [|#:objective| any/c]
          #:objective-fn [|#:objective-fn| (or/c #f (-> f32vector? dmatrix? any))]
          #:eta [|#:eta| any/c]
          #:max-depth [|#:max-depth| any/c]
          #:num-class [|#:num-class| any/c]
          #:eval-metric [|#:eval-metric| any/c]
          #:verbosity [|#:verbosity| any/c])
         #:pre/desc (X |#:ncol| |#:columns| |#:labels| |#:weights| |#:objective-fn|)
         (training-input-agrees X |#:ncol| |#:columns| |#:labels| |#:weights| |#:objective-fn|)
         [result booster?])
    'train)]
  [booster-set-param! (-> booster? any/c any/c void?)]
  [booster-update-one-iter! (-> booster? exact-integer? dmatrix? void?)]
  [booster-train-one-iter!
   (-> booster? exact-integer? dmatrix? any/c any/c void?)]
  [booster->bytes (-> booster? bytes?)]
  [bytes->booster (-> bytes? booster?)]
  [predict
   (rename-contract
    (->i ([b booster?] [X data-or-dmatrix/c])
         (#:ncol [|#:ncol| (X) (raw-only/c X (ncol/c X))]
          #:columns [|#:columns| (X) (raw-only/c X (columns/c X))]
          #:missing [|#:missing| (X) (raw-only/c X missing/c)]
          #:validate-features? [|#:validate-features?| any/c]
          #:output [|#:output| output/c]
          #:iteration-end [|#:iteration-end| exact-nonnegative-integer?]
          #:as [|#:as| (or/c 'list 'f32vector)])
         #:pre/desc (X |#:ncol| |#:columns|) (input-agrees X |#:ncol| |#:columns|)
         [result predictions/c])
    'predict)]
  [save-model (-> booster? path-string? void?)]
  [load-model (-> path-string? booster?)]
  [booster (-> booster?)]
  [booster->model-bytes (->* (booster?) (#:format (or/c "json" "ubj")) bytes?)]
  [model-bytes->booster (-> bytes? booster?)]
  [booster-eval-one-iter (-> booster? exact-integer?
                             (listof (cons/c string? dmatrix?))
                             string?)]
  [booster-cache (-> booster? (listof dmatrix?))]
  [parse-eval-line (-> string? (hash/c string? real?))]
  [cuda-available? (-> boolean?)])
 dmatrix?
 booster?)

(module+ main
  (printf "xgboost version: ~a\n" (xgboost-version))
  (define dtrain
    (dmatrix '((1.0 2.0 0.5)
               (2.0 1.0 1.5)
               (3.0 0.5 0.0)
               (0.5 3.0 2.0))
             #:labels '(3.5 3.5 6.5 2.0)))
  (define b
    (train dtrain
           #:objective "reg:squarederror"
           #:max-depth 2
           #:eta 0.2
           #:verbosity 0
           #:rounds 5))
  (printf "first prediction: ~a\n" (car (predict b dtrain))))
