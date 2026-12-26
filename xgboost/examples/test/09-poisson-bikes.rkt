#lang racket/base

(module+ test
  (require rackunit
           "../09-poisson-bikes.rkt")

  (check < error (/ error-of-mean 2))
  (check-true (andmap positive? predicted)))
