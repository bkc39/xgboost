#lang racket/base

(module+ test
  (require rackunit
           "../20-inplace-predict-dense.rkt")

  (check-equal? (length expected) 3)
  (check-equal? from-rows expected)
  (check-equal? from-columns expected)
  (check-equal? from-sparse expected))
