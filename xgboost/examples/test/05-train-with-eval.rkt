#lang racket/base

;; Runner + tests for the literate example ../05-train-with-eval.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require xgboost
         "../05-train-with-eval.rkt")

(module+ main
  (define-values (booster _train-scores _eval-scores predictions) (run-example))
  (printf "~a rounds, of which round ~a is the best: eval-rmse ~a\n"
          (booster-boosted-rounds booster)
          (booster-best-iteration booster)
          (booster-best-score booster))
  (printf "predictions of that round: ~a\n" predictions))

(module+ test
  (require rackunit)
  (define-values (booster train-scores eval-scores predictions) (run-example))
  (define best (booster-best-iteration booster))
  (define rounds (booster-boosted-rounds booster))
  (check-true (< 0 best rounds 200))
  (check-equal? rounds (+ best 6))
  (check-equal? (length train-scores) rounds)
  (check-equal? (list-ref eval-scores best) (booster-best-score booster))
  (check-equal? (apply min eval-scores) (booster-best-score booster))
  (check-equal? (length predictions) 4))
