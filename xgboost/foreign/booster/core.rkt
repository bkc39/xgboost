#lang racket/base

;; Booster lifecycle and training-step primitives: creation, reset, slicing,
;; shape queries, parameter setting, and the per-iteration update calls.

(require ffi/vector
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt"
         (only-in "kept-predictions.rkt"
                  change-params!
                  complete-predictions!
                  end-use!
                  keep-cache!
                  replace-model!
                  start-use!
                  train!))

(provide booster-create
         booster-reset!
         booster-slice
         booster-boosted-rounds
         booster-num-feature
         booster-set-param!
         booster-update-one-iter!
         booster-train-one-iter!)

;; XGBoost's XGBoosterCreate stores the cache DMatrix handles for prediction
;; result caching and expects them to outlive the booster.  At the C level it
;; only keeps weak references — so if Racket GCs a cache DMatrix while the
;; booster still exists, subsequent operations would touch freed memory.  The
;; booster struct's cache field pins those DMatrices alive for the booster's
;; lifetime; no out-of-band retention table is needed.
(define (booster-create [cache '()])
  (define b
    (wrap-booster (xgb-handle 'booster-create
                              (xgb-booster-create/raw (map dmatrix-handle cache)))
                  cache))
  (keep-cache! b)
  b)

(define (booster-reset! b)
  (xgb-check 'booster-reset! (replace-model! b (lambda () (xgb-booster-reset/raw b)))))

(define (booster-slice b begin-layer end-layer [step 1])
  (wrap-booster (xgb-handle 'booster-slice
                            (xgb-booster-slice/raw b begin-layer end-layer step))
                '()))

(define (booster-boosted-rounds h #:who [who 'booster-boosted-rounds])
  (xgb-check who (xgb-booster-boosted-rounds/raw h)))

(define (booster-num-feature h #:who [who 'booster-num-feature])
  (xgb-check who (xgb-booster-num-feature/raw h)))

;; A learning rate may change in every round, and to learn the widths again is slow.
(define (booster-set-param! h key value)
  (define (raw)
    (xgb-booster-set-param/raw h key value))
  (xgb-check 'booster-set-param!
             (if (member key '("eta" "learning_rate"))
                 (raw)
                 (change-params! h raw))))

(define (booster-update-one-iter! h iter dtrain)
  (define use (start-use! 'booster-update-one-iter! h dtrain))
  (xgb-check 'booster-update-one-iter!
             (train! h (lambda () (xgb-booster-update-one-iter/raw h iter dtrain))))
  (end-use! use #f))

(define (booster-train-one-iter! h iter dtrain grad hess)
  (unless (= (f32vector-length grad) (f32vector-length hess))
    (error 'booster-train-one-iter!
           "gradient length ~a does not match Hessian length ~a"
           (f32vector-length grad)
           (f32vector-length hess)))
  (define-values (nrow n-outputs) (gradient-shape (f32vector-length grad) (dmatrix-rows dtrain)))
  (complete-predictions! 'booster-train-one-iter! h dtrain n-outputs)
  (xgb-check 'booster-train-one-iter!
             (train! h
                     (lambda ()
                       (xgb-booster-train-one-iter/raw h dtrain iter grad hess nrow n-outputs)))))

(define (gradient-shape len rows)
  (cond
    [(zero? rows) (values len 1)]
    [(and (positive? len) (zero? (remainder len rows))) (values rows (quotient len rows))]
    [else (error 'booster-train-one-iter! "gradient length ~a does not fit ~a rows" len rows)]))
