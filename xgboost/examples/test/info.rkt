#lang info

#|review: ignore|#

(define test-omit-paths '("24-cuda-regression.rkt"))

(define test-timeouts
  '(("07-robust-regression.rkt" 300)
    ("08-quantile-regression.rkt" 300)
    ("09-poisson-bikes.rkt" 300)
    ("10-aft-survival.rkt" 300)
    ("19-booster-dumps-feature-scores.rkt" 300)
    ("20-inplace-predict-dense.rkt" 300)
    ("24-cuda-regression.rkt" 300)
    ("26-booster-snapshot.rkt" 300)
    ("28-param-recipes.rkt" 300)
    ("30-iris-polars.rkt" 300)
    ("31-callbacks.rkt" 300)
    ("32-cross-validation.rkt" 300)
    ("33-categorical.rkt" 300)
    ("34-classifier.rkt" 300)
    ("35-regressor.rkt" 300)
    ("36-ranker.rkt" 300)
    ("37-random-forest.rkt" 300)
    ("38-quantile-dmatrix.rkt" 300)))
