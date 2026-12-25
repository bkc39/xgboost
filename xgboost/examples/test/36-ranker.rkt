#lang racket/base

;; Runner + tests for the literate example ../36-ranker.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in racket/format ~r)
         "../36-ranker.rkt")

(module+ main
  (define results (run-example))
  (printf "the worst days of August: ~a\n" (hash-ref results 'worst-days))
  (printf "their grades: ~a\n" (hash-ref results 'grades))
  (printf "NDCG ~a, by date ~a\n"
          (~r (hash-ref results 'ndcg) #:precision '(= 3))
          (~r (hash-ref results 'ndcg-by-date) #:precision '(= 3))))

(module+ test
  (require rackunit)
  (define results (run-example))
  (check >= (hash-ref results 'ndcg) 0.9)
  (check > (hash-ref results 'ndcg) (hash-ref results 'ndcg-by-date)))
