#lang racket/base

(module+ test
  (require rackunit
           "../09-poisson-bikes.rkt")

  (check < model-rmse (/ mean-rmse 2))
  (check-true (andmap positive? predicted)))
