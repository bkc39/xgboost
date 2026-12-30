#lang scribble/lp2

@(require (for-label ffi/vector
                     racket/base
                     racket/list
                     racket/math
                     xgboost))

@section[#:tag "ex-quantile-dmatrix"]{Much data in less memory}

@margin-note{Source: @filepath{xgboost/examples/38-quantile-dmatrix.rkt}}

XGBoost sorts the values of each feature into bins, and looks for splits between them. A
@racket[quantile-dmatrix] has only the bins, so it is much smaller than a @racket[dmatrix].
@racket[columns->quantile-dmatrix] makes one without copying the numbers first.

The data is drawn here: ten features between 0 and 1, of which five shape the target
(J. H. Friedman, @italic{Multivariate Adaptive Regression Splines}, 1991), and noise with a
standard deviation of 0.29:

@chunk[<*>
(require ffi/vector
         racket/list
         racket/math
         xgboost)

(provide dtest error model test-columns)

(define (target x1 x2 x3 x4 x5)
  (+ (* 10 (sin (* pi x1 x2)))
     (* 20 (sqr (- x3 1/2)))
     (* 10 x4)
     (* 5 x5)
     (random)))

(define (draw-columns rows)
  (for/list ([_ (in-range 10)])
    (define column (make-f32vector rows))
    (for ([row (in-range rows)])
      (f32vector-set! column row (random)))
    column))

(define (draw-targets columns)
  (apply map target (map f32vector->list (take columns 5))))

(random-seed 0)
(define columns (draw-columns 50000))
(define targets (draw-targets columns))
(define test-columns (draw-columns 10000))
(define test-targets (draw-targets test-columns))]

The number of bins is that of the training. The test data takes the bins of the training data,
with @racket[#:ref], and can then score each round:

@chunk[<*>
(define dtrain
  (columns->quantile-dmatrix columns #:labels targets #:max-bin 64))
(define dtest
  (columns->quantile-dmatrix test-columns #:labels test-targets #:ref dtrain))

(define model
  (train dtrain
         #:params '((max-bin . 64))
         #:rounds 500
         #:eta 0.3
         #:max-depth 6
         #:evals (list (cons "test" dtest))
         #:early-stopping-rounds 10
         #:verbose-eval #f))

(define error (booster-best-score model))
(printf "error: ~a after ~a rounds\n" error (booster-boosted-rounds model))]

New data needs no bins. The model predicts the same from the columns:

@chunk[<*>
(printf "same predictions: ~a\n"
        (equal? (inplace-predict-columns model test-columns)
                (predict model dtest)))]
