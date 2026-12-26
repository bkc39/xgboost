#lang racket/base

(module+ test
  (require polars
           rackunit
           "../30-iris-polars.rkt")

  (check-equal? (len flowers) 150)
  (check-equal? (length predicted) 38)
  (check >= accuracy 9/10))
