#lang racket/base

(module+ test
  (require rackunit
           "../../main.rkt"
           "../31-callbacks.rkt")

  (check < (test-cost by-cost) (* 0.8 (test-cost by-square)))
  (check < (+ (shortfalls by-cost) 5) (shortfalls by-square))
  (for ([model (in-list (list by-cost by-square))])
    (check < (booster-boosted-rounds model) 1000)
    (check-equal? (booster-boosted-rounds model) (add1 (booster-best-iteration model)))))
