#lang racket/base

;; Runner + tests for the literate example ../33-categorical.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in racket/format ~r)
         "../33-categorical.rkt")

(define (money x)
  (~r x #:precision '(= 2)))

(module+ main
  (define results (run-example))
  (printf "the model's categories: ~s\n" (hash-ref results 'categories))
  (printf "mean error ~a thousand with the maker, ~a without\n"
          (money (hash-ref results 'error))
          (money (hash-ref results 'error-without-maker)))
  (printf "a Volvo of 2 years: ~a thousand, a new maker's car: ~a\n"
          (money (hash-ref results 'volvo))
          (money (hash-ref results 'new-maker))))

(module+ test
  (require rackunit)
  (define results (run-example))
  (check-equal? (hash-ref results 'categories) '(("maker" "Audi" "Fiat" "Opel" "Skoda" "Volvo")))
  (check-true (< (hash-ref results 'error) 0.5))
  (check-true (> (hash-ref results 'error-without-maker) 5.0))
  (check-= (hash-ref results 'volvo) (* 38.0 0.81) 1.0)
  (check-equal? (hash-ref results 'volvo-after-loading) (hash-ref results 'volvo))
  (check-true (< 5.0 (hash-ref results 'new-maker) 42.0)))
