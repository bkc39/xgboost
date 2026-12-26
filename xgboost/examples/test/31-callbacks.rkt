#lang racket/base

(module+ test
  (require rackunit
           "../../main.rkt"
           "../31-callbacks.rkt")

  (define (test-cost model)
    (cdr (cost (predict model dtest #:as 'f32vector) dtest)))
  (check < (test-cost by-cost) (* 0.8 (test-cost by-square)))
  (check < (+ (shortfalls by-cost) 5) (shortfalls by-square)))
