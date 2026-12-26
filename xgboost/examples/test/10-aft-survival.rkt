#lang racket/base

(module+ test
  (require racket/dict
           (only-in racket/list first last)
           rackunit
           "../../main.rkt"
           "../10-aft-survival.rkt")

  (check > (median-time able) (* 2 (median-time weak)))
  (check-true (andmap (lambda (patient) (< 0 (cdr patient) +inf.0)) (append able weak)))
  (define scores (dict-ref (dict-ref (booster-eval-history model) "test") "aft-nloglik"))
  (check > (first scores) (last scores)))
