#lang racket/base

(module+ test
  (require (only-in racket/list argmax)
           rackunit
           "../../main.rkt"
           "../34-classifier.rkt")

  (check >= accuracy 9/10)
  (define right
    (for/sum ([(pair n) (in-hash confusion)] #:when (equal? (car pair) (cdr pair))) n))
  (check-equal? (/ right (apply + (hash-values confusion))) accuracy)
  (define classes (xgb-classifier-result-classes fit))
  (for ([row (in-list probabilities)] [species (in-list predicted)])
    (check-= (apply + row) 1 1e-5)
    (check-equal? (cdr (argmax car (map cons row classes))) species)))
