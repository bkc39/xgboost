#lang racket/base

(module+ test
  (require rackunit
           "../34-classifier.rkt")

  (check >= accuracy 9/10)
  (define right
    (for/sum ([(pair n) (in-hash confusion)] #:when (equal? (car pair) (cdr pair))) n))
  (check-equal? (/ right (apply + (hash-values confusion))) accuracy)
  (for ([row (in-list probabilities)])
    (check-= (apply + row) 1 1e-5)))
