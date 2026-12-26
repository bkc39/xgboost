#lang racket/base

(module+ test
  (require rackunit
           "../../main.rkt"
           "../37-random-forest.rkt")

  (check >= accuracy 9/10)
  (define forest (xgb-classifier-result-booster fit))
  (check-equal? (booster-boosted-rounds forest) 1)
  (check-equal? (length (booster-dump forest)) 600))
