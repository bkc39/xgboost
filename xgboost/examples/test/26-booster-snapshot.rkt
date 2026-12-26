#lang racket/base

(module+ test
  (require rackunit
           "../26-booster-snapshot.rkt")

  (check-equal? note "30")
  (check-true resumed-exactly?))
