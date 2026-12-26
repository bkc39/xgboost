#lang racket/base

(module+ test
  (require (only-in racket/list first)
           rackunit
           "../../main.rkt"
           "../36-ranker.rkt")

  (check >= ndcg 0.8)
  (check-equal? (length worst) 5)
  (check >= (first (first worst)) 2)
  (for ([score (in-list scores)] [prediction (in-list (predict model dtest))])
    (check-= score prediction 1e-5)))
