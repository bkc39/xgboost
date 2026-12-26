#lang racket/base

(module+ test
  (require rackunit
           "../07-robust-regression.rkt")

  (define squared (mean-error "reg:squarederror"))
  (check < (mean-error "reg:absoluteerror") (- squared 10))
  (check < (mean-error "reg:pseudohubererror" '(huber_slope . 100)) (- squared 10)))
