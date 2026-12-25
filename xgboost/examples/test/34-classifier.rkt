#lang racket/base

;; Runner + tests for the literate example ../34-classifier.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in racket/format ~r)
         "../34-classifier.rkt")

(module+ main
  (define results (run-example))
  (printf "classes: ~s\n" (hash-ref results 'classes))
  (printf "accuracy: ~a\n" (~r (hash-ref results 'accuracy) #:precision 3))
  (printf "probabilities of the first flower: ~s\n" (hash-ref results 'first-probabilities)))

(module+ test
  (require rackunit)
  (define results (run-example))
  (check-equal? (hash-ref results 'classes) '("Iris-setosa" "Iris-versicolor" "Iris-virginica"))
  (check >= (hash-ref results 'accuracy) 0.9)
  (check-equal? (hash-ref results 'predicted-after-loading) (hash-ref results 'predicted))
  (check-= (apply + (hash-ref results 'first-probabilities)) 1.0 1e-6))
