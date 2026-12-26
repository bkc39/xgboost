#lang racket/base

(module+ test
  (require (only-in racket/list first third)
           rackunit
           "../08-quantile-regression.rkt")

  (for ([interval (in-list intervals)])
    (check-equal? (length interval) 3)
    (check < (first interval) (third interval)))
  (check-= coverage 2/3 0.1))
