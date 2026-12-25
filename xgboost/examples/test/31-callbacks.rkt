#lang racket/base

;; Runner + tests for the literate example ../31-callbacks.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in racket/dict dict-ref)
         (only-in racket/list drop-right last)
         (only-in threading ~>)
         xgboost
         "../31-callbacks.rkt")

(define (shares model)
  (~> model booster-eval-history (dict-ref "valid") (dict-ref "within-10")))

(module+ main
  (define-values (first-model best-model) (run-example))
  (printf "after ~a rounds, ~a of the held-out prices are within 10\n"
          (booster-boosted-rounds first-model)
          (last (shares first-model)))
  (printf "after ~a rounds, ~a are\n"
          (booster-boosted-rounds best-model)
          (booster-best-score best-model)))

(module+ test
  (require rackunit)
  (define-values (first-model best-model) (run-example))
  (define first-shares (shares first-model))
  (define later-shares (shares best-model))
  (define first-rounds (booster-boosted-rounds first-model))
  (define best (booster-best-iteration best-model))
  (check-equal? (length first-shares) first-rounds)
  (check-true (andmap (lambda (share) (< share 0.5)) (drop-right first-shares 1)))
  (check-true (>= (last first-shares) 0.5))
  (check-true (> best first-rounds))
  (check-equal? (booster-boosted-rounds best-model) (add1 best))
  (check-equal? (booster-best-score best-model) (apply max later-shares))
  (check-equal? (length later-shares) (+ (- best first-rounds) 11))
  (check-true (> (booster-best-score best-model) (last first-shares))))
