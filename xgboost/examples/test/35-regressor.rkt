#lang racket/base

;; Runner + tests for the literate example ../35-regressor.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in racket/dict dict-keys in-dict)
         (only-in racket/format ~r)
         (only-in racket/list first)
         "../35-regressor.rkt")

(define (rounded x)
  (~r x #:precision '(= 2)))

(module+ main
  (define results (run-example))
  (printf "best round ~a of ~a\n" (hash-ref results 'best-round) (hash-ref results 'rounds))
  (printf "RMSE ~a, of the mean alone ~a\n"
          (rounded (hash-ref results 'rmse))
          (rounded (hash-ref results 'rmse-of-the-mean)))
  (for ([(name importance) (in-dict (hash-ref results 'importances))])
    (printf "~a ~a\n" name (rounded importance))))

(module+ test
  (require rackunit)
  (define results (run-example))
  (check-equal? (hash-ref results 'rounds) (+ (hash-ref results 'best-round) 21))
  (check < (hash-ref results 'rmse) 75.0)
  (check < (hash-ref results 'rmse) (hash-ref results 'rmse-of-the-mean))
  (check-equal? (first (dict-keys (hash-ref results 'importances))) "ltg"))
