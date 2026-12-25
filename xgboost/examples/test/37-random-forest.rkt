#lang racket/base

;; Runner + tests for the literate example ../37-random-forest.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in racket/format ~r)
         "../37-random-forest.rkt")

(define (rounded x)
  (~r x #:precision 3))

(module+ main
  (define results (run-example))
  (printf "forest: accuracy ~a in ~a round\n"
          (rounded (hash-ref results 'forest-accuracy))
          (hash-ref results 'forest-rounds))
  (printf "boosted: accuracy ~a in ~a rounds\n"
          (rounded (hash-ref results 'boosted-accuracy))
          (hash-ref results 'boosted-rounds)))

(module+ test
  (require rackunit)
  (define results (run-example))
  (check >= (hash-ref results 'forest-accuracy) 0.9)
  (check-equal? (hash-ref results 'forest-rounds) 1)
  (check-equal? (hash-ref results 'boosted-rounds) 50))
