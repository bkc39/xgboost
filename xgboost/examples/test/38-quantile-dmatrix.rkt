#lang racket/base

(module+ test
  (require rackunit
           xgboost
           "../38-quantile-dmatrix.rkt")

  (check < error 0.6)
  (check-pred quantile-dmatrix? dtest)
  (check-equal? (inplace-predict-columns model test-columns) (predict model dtest)))
