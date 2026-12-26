#lang racket/base

(module+ test
  (require racket/dict
           rackunit
           "../../main.rkt"
           "../32-cross-validation.rkt")

  (define deepest (cv-result-best-score (dict-ref results 6)))
  (for ([(tried scores) (in-dict results)] #:unless (= tried 6))
    (check < (+ (cv-result-best-score scores) 1) deepest))
  (check-not-equal? depth 6)
  (check-equal? (booster-boosted-rounds model) (add1 (cv-result-best-iteration best))))
