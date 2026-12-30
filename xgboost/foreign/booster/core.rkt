#lang racket/base

;; Booster lifecycle and training-step primitives: creation, reset, slicing,
;; shape queries, parameter setting, and the per-iteration update calls.

(require ffi/vector
         (only-in racket/dict in-dict)
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt"
         (only-in "kept-outputs.rkt" check-param-outputs params->json)
         (only-in "kept-predictions.rkt"
                  change-params!
                  count-version!
                  create-booster
                  follow-margin!
                  replace-model!
                  train!
                  train-with-gradients!
                  use-predictions!))

(provide booster-create
         booster-reset!
         booster-slice
         booster-boosted-rounds
         booster-num-feature
         booster-set-param!
         booster-set-params!
         booster-update-one-iter!
         booster-train-one-iter!)

;; XGBoost's XGBoosterCreate stores the cache DMatrix handles for prediction
;; result caching and expects them to outlive the booster.  At the C level it
;; only keeps weak references — so if Racket GCs a cache DMatrix while the
;; booster still exists, subsequent operations would touch freed memory.  The
;; booster struct's cache field pins those DMatrices alive for the booster's
;; lifetime; no out-of-band retention table is needed.
(define (booster-create [cache '()])
  (define handles (map dmatrix-handle cache))
  (xgb-handle 'booster-create
              (create-booster cache (lambda () (xgb-booster-create/raw handles)))))

(define (booster-reset! b #:who [who 'booster-reset!])
  (xgb-check who (replace-model! b (lambda () (xgb-booster-reset/raw b)))))

(define (booster-slice b begin-layer end-layer [step 1])
  (define slice
    (wrap-booster (xgb-handle 'booster-slice
                              (xgb-booster-slice/raw b begin-layer end-layer step))
                  '()))
  (count-version! slice)
  slice)

(define (booster-boosted-rounds h #:who [who 'booster-boosted-rounds])
  (xgb-check who (xgb-booster-boosted-rounds/raw h)))

(define (booster-num-feature h #:who [who 'booster-num-feature])
  (xgb-check who (xgb-booster-num-feature/raw h)))

;; A learning rate may change in every round, and to learn the widths again is slow.
(define (rate? key)
  (member key '("eta" "learning_rate")))

(define (booster-set-param! h key value #:who [who 'booster-set-param!])
  (define (raw)
    (xgb-booster-set-param/raw h key value))
  (check-param-outputs who h (list (cons key value)))
  (xgb-check who
             (change-params! h raw #:outputs? (not (rate? key)))))

(define (booster-set-params! h params #:who [who 'booster-set-params!])
  (define config (params->json params))
  (define (raw)
    (xgb-booster-set-params/raw h config))
  (define only-rates?
    (for/and ([(key _value) (in-dict params)])
      (rate? key)))
  (check-param-outputs who h params)
  (xgb-check who (change-params! h raw #:outputs? (not only-rates?))))

(define (booster-update-one-iter! h iter dtrain #:who [who 'booster-update-one-iter!])
  (define (raw)
    (train! h (lambda () (xgb-booster-update-one-iter/raw h iter dtrain))))
  (follow-margin! who h dtrain)
  (xgb-check who (use-predictions! h (list dtrain) raw)))

(define (booster-train-one-iter! h iter dtrain grad hess #:who [who 'booster-train-one-iter!])
  (define len (f32vector-length grad))
  (unless (= len (f32vector-length hess))
    (raise-arguments-error who
                           "the gradient and the Hessian have different lengths"
                           "values of the gradient" len
                           "values of the Hessian" (f32vector-length hess)))
  (define (raw outputs)
    (xgb-booster-train-one-iter/raw h dtrain iter grad hess (dmatrix-rows dtrain) outputs))
  (train-with-gradients! who h dtrain len raw))
