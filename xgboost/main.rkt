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

(require (for-syntax racket/base)
         (only-in ffi/vector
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
         (only-in "core/callback.rkt"
                  early-stopping
                  learning-rate-scheduler
                  training-callback
                  training-callback?
                  training-checkpoint)
         (only-in "core/categories.rkt" booster-categories dmatrix-categories)
         "core/category-contracts.rkt"
         "core/cv.rkt"
         "core/dmatrix.rkt"
         (only-in "core/evaluation.rkt" booster-eval-history eval-history->dataframe)
         (only-in "core/folds.rkt" folds-agree folds/c)
         "core/global.rkt"
         "core/input-contracts.rkt"
         (only-in "core/model-contracts.rkt" tree-model/c)
         "core/persist.rkt"
         "core/predict.rkt"
         "core/prediction-contracts.rkt"
         "core/quantile-contracts.rkt"
         "core/quantile.rkt"
         "core/query-contracts.rkt"
         (only-in "core/row-values.rkt" dataframe-column->f32vector series->f32vector)
         "core/train.rkt"
         "core/training-contracts.rkt"
         (only-in "core/trees.rkt" trees->dataframe)
         (only-in "foreign/booster/slice-contract.rkt" booster-slice/c)
         "estimators.rkt")

;; In `->i`, an argument is named after its keyword: a violation then reads "in:
;; the #:labels argument of dmatrix".

;; The contract of a constructor of a DMatrix. `source` is what the per-row and
;; per-feature keywords must fit; it may use every `arg` and `option`. `categorical`
;; is the option that must agree with them, and `ref` that of a DMatrix whose bins the
;; result has, if there is one.
(define-syntax-parse-rule (constructor/c name:id ([arg:id arg/c:expr ...+] ...)
                                         (~seq keyword:keyword [option:id option/c:expr ...+]) ...
                                         #:source source:expr
                                         (~optional (~seq #:categorical categorical:id))
                                         (~optional (~seq #:ref ref:id))
                                         (~optional (~seq #:result result/c:expr)))
  #:with named #'`(("#:labels" . ,|#:labels|)
                   ("#:weights" . ,|#:weights|)
                   ("#:base-margin" . ,|#:base-margin|)
                   ("#:qid" . ,|#:qid|)
                   ("#:label-lower-bound" . ,|#:label-lower-bound|)
                   ("#:label-upper-bound" . ,|#:label-upper-bound|))
  (rename-contract
   (->i ([arg arg/c ...] ...)
        ((~@ keyword [option option/c ...]) ...
         #:missing [|#:missing| missing/c]
         #:labels [|#:labels| (arg ... option ...) (labels/c source)]
         #:weights [|#:weights| (arg ... option ... |#:group| |#:qid|)
                                (weights/c source #:group |#:group| #:qid |#:qid|)]
         #:base-margin [|#:base-margin| (arg ... option ...) (base-margin/c source)]
         #:group [|#:group| (arg ... option ...) (group/c source)]
         #:qid [|#:qid| (arg ... option ...) (row-values/c source #:ids? #t)]
         #:label-lower-bound [|#:label-lower-bound| (arg ... option ...) (row-values/c source)]
         #:label-upper-bound [|#:label-upper-bound| (arg ... option ...) (row-values/c source)]
         #:feature-names [|#:feature-names| (feature-names/c)]
         #:feature-types [|#:feature-types| (feature-types/c)]
         #:feature-weights [|#:feature-weights| feature-weights/c])
        #:pre/desc (arg ... option ... |#:labels| |#:weights| |#:base-margin| |#:group| |#:qid|
                        |#:label-lower-bound| |#:label-upper-bound|
                        |#:feature-names| |#:feature-types| |#:feature-weights|)
        (input-agrees source
                      #:named named
                      #:per-feature `(("#:feature-names" . ,|#:feature-names|)
                                      ("#:feature-types" . ,|#:feature-types|)
                                      ("#:feature-weights" . ,|#:feature-weights|))
                      #:group |#:group|
                      #:qid |#:qid|)
        (~? (~@ #:pre/desc (categorical |#:labels| |#:weights| |#:base-margin| |#:qid|
                                        |#:label-lower-bound| |#:label-upper-bound|
                                        |#:feature-types|)
                (categorical-agrees categorical named |#:feature-types|)))
        (~? (~@ #:pre/desc (arg ... option ... |#:labels| |#:weights| |#:base-margin| |#:qid|
                                |#:label-lower-bound| |#:label-upper-bound|
                                |#:feature-names| |#:feature-types|)
                (ref-agrees source ref
                            #:named named
                            (~? (~@ #:categorical categorical))
                            #:feature-names |#:feature-names|
                            #:feature-types |#:feature-types|)))
        [result (~? result/c dmatrix?)])
   'name))

(define-syntax-parse-rule (setter/c name:id (dm:id xs:id) contract:expr)
  (rename-contract (->i ([dm dmatrix?] [xs (dm) contract]) [result void?]) 'name))

(define per-row/c (or/c (listof real?) (listof (listof real?))))

(define (weights-of/c dm)
  (define group-ptr (u32vector-length (dmatrix-get-uint-info dm "group_ptr")))
  (weights/c (data-source dm)
             #:groups (and (positive? group-ptr) (sub1 group-ptr))
             #:optional? #f))

(define objective/c
  (->i ([margins f32vector?] [dm dmatrix?])
       (values [gradient numbers/c] [hessian numbers/c])))

(define (prediction-result/c as)
  (case as
    [(f32vector) f32vector?]
    [(predictions) predictions?]
    [else list?]))

;; The contract of a function that predicts with the booster `b`, which
;; `output/c` may use, from the arguments `arg ...`.
(define-syntax-parse-rule (predictor/c name:expr output/c:expr
                                       ([b:id b/c:expr] [arg:id arg/c:expr ...+] ...)
                                       (option ...)
                                       precondition ...)
  (rename-contract
   (->i ([b b/c] [arg arg/c ...] ...)
        (option ...
         #:validate-features? [|#:validate-features?| any/c]
         #:output [|#:output| (b) output/c]
         #:iteration-range [|#:iteration-range| (b |#:output|)
                                                (iteration-range/c name b |#:output|)]
         #:as [|#:as| (or/c 'list 'f32vector 'predictions)])
        precondition ...
        [result (|#:as|) (prediction-result/c |#:as|)])
   name))

(define (data-predictor/c name X/c #:in-place? in-place?)
  (predictor/c name (if in-place? inplace-output/c (prediction-output/c name b))
               ([b (fitted/c name)] [X X/c])
               (#:ncol [|#:ncol| (X) (raw-only/c X (ncol/c X))]
                #:columns [|#:columns| (X) (raw-only/c X (columns/c X))]
                #:missing [|#:missing| (X) (raw-only/c X missing/c)]
                #:unseen-category
                [|#:unseen-category| (X) (raw-only/c X unseen-category/c 'error)]
                #:base-margin
                [|#:base-margin| (b X |#:ncol|)
                 (raw-only/c X (prediction-margin/c name b (data-source X |#:ncol|)))])
               #:pre/desc (X |#:ncol| |#:columns| |#:base-margin|)
               (input-agrees (data-source X |#:ncol| |#:columns|)
                             #:named `(("#:base-margin" . ,|#:base-margin|)))))

;; The contract of a function that predicts in place from buffers; `rows` may use
;; every `arg`.
(define-syntax-parse-rule (buffer-predictor/c name:expr ([arg:id arg/c:expr ...+] ...)
                                              #:rows rows:expr)
  (predictor/c name inplace-output/c ([b (fitted/c name)] [arg arg/c ...] ...)
               (#:missing [|#:missing| missing/c]
                #:base-margin
                [|#:base-margin| (b arg ...)
                 (prediction-margin/c name b (buffer-source rows #f))])))

;; The contract of `train` and of `cv`, whose own options and preconditions may use `X`
;; and the arguments bound for them here.
(define-syntax-parse-rule (trainer/c name:id X/c:expr (option ...) clause ...)
  #:with (X labels weights columns ncol categorical metric-fn early-stopping-rounds)
  (datum->syntax #'name
                 '(X |#:labels| |#:weights| |#:columns| |#:ncol| |#:categorical|
                     |#:metric-fn| |#:early-stopping-rounds|))
  (rename-contract
   (->i ([X X/c])
        (#:labels [labels (X ncol) (raw-only/c X (labels/c (data-source X ncol)))]
         #:weights [weights (X ncol) (raw-only/c X (row-values/c (data-source X ncol)))]
         #:columns [columns (X) (raw-only/c X (columns/c X))]
         #:ncol [ncol (X) (raw-only/c X (ncol/c X))]
         #:missing [|#:missing| (X) (raw-only/c X missing/c)]
         #:categorical [categorical (X columns) (raw-only/c X (categorical/c X columns))]
         #:unseen-category [|#:unseen-category| (X) (raw-only/c X unseen-category/c 'error)]
         #:params [|#:params| params/c]
         #:rounds [|#:rounds| exact-nonnegative-integer?]
         #:objective [|#:objective| any/c]
         #:objective-fn [|#:objective-fn| (or/c #f objective/c)]
         #:eta [|#:eta| eta/c]
         #:max-depth [|#:max-depth| any/c]
         #:num-class [|#:num-class| any/c]
         #:eval-metric [|#:eval-metric| eval-metric/c]
         #:early-stopping-rounds [early-stopping-rounds (or/c #f exact-positive-integer?)]
         #:maximize? [|#:maximize?| (or/c 'auto boolean?)]
         #:verbose-eval [|#:verbose-eval| (or/c boolean? exact-positive-integer?)]
         #:metric-fn [metric-fn (or/c #f metric-fn/c)]
         #:callbacks [|#:callbacks| (listof training-callback?)]
         #:verbosity [|#:verbosity| any/c]
         option ...)
        #:pre/desc (X ncol columns labels weights |#:objective-fn|)
        (training-input-agrees X ncol columns labels weights |#:objective-fn|)
        #:pre/desc (categorical labels weights)
        (categorical-agrees categorical `(("#:labels" . ,labels) ("#:weights" . ,weights)))
        clause ...)
   'name))

(provide
 (contract-out
  [xgboost-version (-> string?)]
  [xgboost-build-info (-> string?)]
  [xgboost-global-config (-> string?)]
  [xgboost-set-global-config! (-> string? void?)]
  [xgboost-register-log-callback! (-> (or/c #f (-> string? any/c)) void?)]
  [dmatrix
   (constructor/c dmatrix ([X data/c])
                  #:ncol [|#:ncol| (X) (ncol/c X)]
                  #:columns [|#:columns| (X) (columns/c X)]
                  #:categorical [|#:categorical| (X |#:columns|) (categorical/c X |#:columns|)]
                  #:unseen-category [|#:unseen-category| unseen-category/c]
                  #:source (data-source X |#:ncol| |#:columns|)
                  #:categorical |#:categorical|)]
  [csr->dmatrix
   (constructor/c csr->dmatrix
                  ([indptr indptr/c] [indices u32vector?]
                   [values (indices) (entries/c indices)]
                   [ncol exact-positive-integer?])
                  #:source (buffer-source (sub1 (u64vector-length indptr)) ncol))]
  [csc->dmatrix
   (constructor/c csc->dmatrix
                  ([indptr indptr/c] [indices u32vector?]
                   [values (indices) (entries/c indices)]
                   [nrow exact-nonnegative-integer?])
                  #:source (buffer-source nrow (sub1 (u64vector-length indptr))))]
  [columns->dmatrix
   (constructor/c columns->dmatrix
                  ([columns f32-columns/c])
                  #:source (buffer-source (f32vector-length (car columns)) (length columns)))]
  [quantile-dmatrix
   (constructor/c quantile-dmatrix ([X data/c])
                  #:ncol [|#:ncol| (X) (ncol/c X)]
                  #:columns [|#:columns| (X) (columns/c X)]
                  #:categorical [|#:categorical| (X |#:columns|) (categorical/c X |#:columns|)]
                  #:unseen-category [|#:unseen-category| unseen-category/c]
                  #:max-bin [|#:max-bin| (|#:ref|) (max-bin/c |#:ref|)]
                  #:ref [|#:ref| (or/c #f quantile-dmatrix?)]
                  #:nthread [|#:nthread| (or/c #f exact-positive-integer?)]
                  #:source (data-source X |#:ncol| |#:columns|)
                  #:categorical |#:categorical|
                  #:ref |#:ref|
                  #:result quantile-dmatrix?)]
  [csr->quantile-dmatrix
   (constructor/c csr->quantile-dmatrix
                  ([indptr indptr/c] [indices u32vector?]
                   [values (indices) (entries/c indices)]
                   [ncol exact-positive-integer?])
                  #:max-bin [|#:max-bin| (|#:ref|) (max-bin/c |#:ref|)]
                  #:ref [|#:ref| (or/c #f quantile-dmatrix?)]
                  #:nthread [|#:nthread| (or/c #f exact-positive-integer?)]
                  #:source (buffer-source (sub1 (u64vector-length indptr)) ncol)
                  #:ref |#:ref|
                  #:result quantile-dmatrix?)]
  [csc->quantile-dmatrix
   (constructor/c csc->quantile-dmatrix
                  ([indptr indptr/c] [indices u32vector?]
                   [values (indices) (entries/c indices)]
                   [nrow exact-nonnegative-integer?])
                  #:max-bin [|#:max-bin| (|#:ref|) (max-bin/c |#:ref|)]
                  #:ref [|#:ref| (or/c #f quantile-dmatrix?)]
                  #:nthread [|#:nthread| (or/c #f exact-positive-integer?)]
                  #:source (buffer-source nrow (sub1 (u64vector-length indptr)))
                  #:ref |#:ref|
                  #:result quantile-dmatrix?)]
  [columns->quantile-dmatrix
   (constructor/c columns->quantile-dmatrix
                  ([columns f32-columns/c])
                  #:max-bin [|#:max-bin| (|#:ref|) (max-bin/c |#:ref|)]
                  #:ref [|#:ref| (or/c #f quantile-dmatrix?)]
                  #:nthread [|#:nthread| (or/c #f exact-positive-integer?)]
                  #:source (buffer-source (f32vector-length (car columns)) (length columns))
                  #:ref |#:ref|
                  #:result quantile-dmatrix?)]
  [quantile-dmatrix? (-> any/c boolean?)]
  [quantile-dmatrix-max-bin (-> quantile-dmatrix? (integer-in 2 2147483647))]
  [uri->dmatrix
   (->* (path-string?) (#:format (or/c #f "libsvm" "csv") #:silent? any/c) dmatrix?)]
  [series->f32vector (-> series? f32vector?)]
  [dataframe-column->f32vector
   (rename-contract
    (->i ([df dataframe?] [column (df) (dataframe-column/c df)]) [result f32vector?])
    'dataframe-column->f32vector)]
  [dmatrix-rows (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix-cols (-> dmatrix? exact-nonnegative-integer?)]
  [dmatrix->list (-> dmatrix? (listof (listof real?)))]
  [dmatrix-show (->* (dmatrix?) (output-port?) void?)]
  [dmatrix-slice
   (->* ((kept-values/c "sliced") (or/c list? vector? s32vector?))
        (#:allow-groups? any/c)
        dmatrix?)]
  [dmatrix-save-binary!
   (->* ((kept-values/c "saved") path-string?) (#:silent? any/c) void?)]
  [dmatrix-set-label!
   (setter/c dmatrix-set-label! (dm xs) (labels/c (data-source dm) #:optional? #f))]
  [dmatrix-set-weight! (setter/c dmatrix-set-weight! (dm xs) (weights-of/c dm))]
  [dmatrix-set-base-margin!
   (setter/c dmatrix-set-base-margin! (dm xs) (base-margin/c (data-source dm) #:optional? #f))]
  [dmatrix-set-label-lower-bound!
   (setter/c dmatrix-set-label-lower-bound! (dm xs) (row-values/c (data-source dm) #:optional? #f))]
  [dmatrix-set-label-upper-bound!
   (setter/c dmatrix-set-label-upper-bound! (dm xs) (row-values/c (data-source dm) #:optional? #f))]
  [dmatrix-set-group!
   (setter/c dmatrix-set-group! (dm sizes) (group/c (data-source dm) #:optional? #f))]
  [dmatrix-set-feature-names!
   (setter/c dmatrix-set-feature-names! (dm names) (feature-names/c (dmatrix-cols dm)))]
  [dmatrix-set-feature-types!
   (setter/c dmatrix-set-feature-types! (dm types) (feature-types/c (dmatrix-cols dm)))]
  [dmatrix-label (-> dmatrix? per-row/c)]
  [dmatrix-weight (-> dmatrix? (listof real?))]
  [dmatrix-base-margin (-> dmatrix? per-row/c)]
  [dmatrix-group-ptr (-> dmatrix? (listof exact-nonnegative-integer?))]
  [dmatrix-feature-names (-> dmatrix? (listof string?))]
  [dmatrix-feature-types (-> dmatrix? (listof string?))]
  [dmatrix-categories (-> dmatrix? categories/c)]
  [dmatrix-quantile-cut
   (-> dmatrix? (values (listof exact-nonnegative-integer?) f32vector?))]
  [booster-num-feature (-> booster? exact-nonnegative-integer?)]
  [booster-boosted-rounds (-> booster? exact-nonnegative-integer?)]
  [booster-reset! (-> (fitted/c 'booster-reset!) void?)]
  [booster-slice booster-slice/c]
  [booster-set-attr! (-> booster? attribute-key/c string? void?)]
  [booster-attr (-> booster? string? (or/c #f string?))]
  [booster-attr-names (-> booster? (listof string?))]
  [booster-delete-attr! (-> booster? string? void?)]
  [booster-eval-history (-> booster? eval-history/c)]
  [booster-best-iteration (-> booster? (or/c #f exact-nonnegative-integer?))]
  [booster-best-score (-> booster? (or/c #f flonum?))]
  [eval-history/c flat-contract?]
  [eval-history->dataframe (-> (and/c eval-history/c pair?) dataframe?)]
  [booster-set-feature-names! (-> booster? (and/c list? (feature-names/c)) void?)]
  [booster-set-feature-types! (-> booster? (and/c list? (feature-types/c)) void?)]
  [booster-feature-names (-> booster? (listof string?))]
  [booster-feature-types (-> booster? (listof string?))]
  [booster-categories (-> booster? categories/c)]
  [booster-config (-> booster? string?)]
  [booster-set-config! (-> booster? string? void?)]
  [booster-dump
   (->* ((fitted/c 'booster-dump))
        (#:format (or/c "text" "json" "dot")
         #:with-stats? any/c
         #:feature-names dump-names/c
         #:feature-types (feature-types/c))
        (listof string?))]
  [booster-feature-score
   (->* ((fitted/c 'booster-feature-score))
        (#:importance-type string?
         #:feature-names (or/c #f (listof string?))
         #:config (or/c #f string?))
        (hash/c symbol? any/c))]
  [trees->dataframe (-> (tree-model/c 'trees->dataframe) dataframe?)]
  [inplace-predict
   (data-predictor/c 'inplace-predict data/c #:in-place? #t)]
  [inplace-predict-csr
   (buffer-predictor/c 'inplace-predict-csr
                       ([indptr indptr/c] [indices u32vector?]
                        [values (indices) (entries/c indices)]
                        [ncol exact-positive-integer?])
                       #:rows (sub1 (u64vector-length indptr)))]
  [inplace-predict-columns
   (buffer-predictor/c 'inplace-predict-columns
                       ([columns f32-columns/c])
                       #:rows (f32vector-length (car columns)))]
  [train
   (trainer/c train data-or-dmatrix/c
              (#:evals [|#:evals| (X |#:labels| |#:weights| |#:columns|)
                                  (evals/c X |#:labels| |#:weights| |#:columns|)]
               #:from [|#:from| (or/c #f booster? path-string? bytes?)])
              #:pre/desc (|#:early-stopping-rounds| |#:evals|)
              (needs-evals "#:early-stopping-rounds" |#:early-stopping-rounds| |#:evals|)
              #:pre/desc (|#:metric-fn| |#:evals|)
              (needs-evals "#:metric-fn" |#:metric-fn| |#:evals|)
              [result booster?])]
  [cv
   (trainer/c cv sliceable-data/c
              (#:folds [|#:folds| (X |#:ncol|) (folds/c X |#:ncol|)]
               #:stratified? [|#:stratified?| any/c]
               #:shuffle? [|#:shuffle?| any/c]
               #:random-state [|#:random-state| (integer-in 0 2147483647)]
               #:keep-models? [|#:keep-models?| any/c])
              #:pre/desc (X |#:ncol| |#:folds| |#:stratified?|)
              (folds-agree X |#:ncol| |#:folds| |#:stratified?|)
              [result cv-result?])]
  [struct cv-result ([scores (listof (cons/c string? (listof flonum?)))]
                     [best-iteration (or/c #f exact-nonnegative-integer?)]
                     [best-score (or/c #f flonum?)]
                     [folds list?]
                     [models (or/c #f (listof booster?))])
    #:omit-constructor]
  [cv-result->dataframe (-> cv-result? dataframe?)]
  [training-callback? (-> any/c boolean?)]
  [training-callback
   (->* ()
        (#:before-training (-> trained/c any)
         #:before-iteration hook/c
         #:after-iteration hook/c
         #:after-training (-> trained/c (or/c booster? void?)))
        training-callback?)]
  [early-stopping
   (->* (#:rounds exact-positive-integer?)
        (#:data-name (or/c #f string?)
         #:metric-name (or/c #f string?)
         #:maximize? (or/c 'auto boolean?)
         #:min-delta (>=/c 0)
         #:save-best? any/c)
        training-callback?)]
  [learning-rate-scheduler
   (-> rates/c training-callback?)]
  [training-checkpoint
   (->* (path-string?)
        (#:name checkpoint-name/c #:interval exact-positive-integer?)
        training-callback?)]
  [booster-set-param!
   (rename-contract (->i ([b booster?] [key any/c] [value (key) (param-value/c key)])
                         [_result void?])
                    '(-> booster? any/c param-value/c void?))]
  [booster-update-one-iter! (-> booster? exact-integer? dmatrix? void?)]
  [booster-train-one-iter!
   (-> booster? exact-integer? dmatrix? numbers/c numbers/c void?)]
  [booster->bytes (-> booster? bytes?)]
  [bytes->booster (-> bytes? booster?)]
  [predict (data-predictor/c 'predict data-or-dmatrix/c #:in-place? #f)]
  [struct predictions ([vector f32vector?] [shape (listof exact-nonnegative-integer?)])]
  [save-model (-> (fitted/c 'save-model) path-string? void?)]
  [load-model (-> path-string? booster?)]
  [booster (-> booster?)]
  [booster->model-bytes
   (->* ((fitted/c 'booster->model-bytes)) (#:format (or/c "json" "ubj")) bytes?)]
  [model-bytes->booster (-> bytes? booster?)]
  [booster-eval-one-iter (-> (fitted/c 'booster-eval-one-iter)
                             exact-integer?
                             (listof (cons/c string? dmatrix?))
                             string?)]
  [booster-cache (-> booster? (listof dmatrix?))]
  [parse-eval-line (-> string? (hash/c string? real?))]
  [cuda-available? (-> boolean?)])
 (all-from-out "estimators.rkt")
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
