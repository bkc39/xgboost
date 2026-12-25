#lang racket/base

;; Runner + tests for the literate example ../32-cross-validation.rkt.
;; The example is a #lang scribble/lp2 program; main/test live here and require
;; its `run-example` provide (lp2 submodules can't see chunk-level bindings).

(require (only-in polars tail)
         (only-in racket/dict dict-ref in-dict)
         (only-in racket/list append* argmin last range)
         (only-in threading ~>)
         xgboost
         "../32-cross-validation.rkt")

(define (best-of results)
  (argmin (lambda (result) (cv-result-best-score (cdr result))) results))

(module+ main
  (define-values (results model) (run-example))
  (for ([(depth result) (in-dict results)])
    (printf "depth ~a: rmse ~a after ~a rounds\n"
            depth
            (~> result cv-result-best-score (real->decimal-string 2))
            (add1 (cv-result-best-iteration result))))
  (~> results best-of cdr cv-result->dataframe (tail 5) println)
  (printf "the model has ~a rounds\n" (booster-boosted-rounds model)))

(module+ test
  (require rackunit)
  (define-values (results model) (run-example))
  (define folds (cv-result-folds (cdar results)))
  (check-equal? (map length folds) '(89 89 88 88 88))
  (check-equal? (sort (append* folds) <) (range 442))
  (for ([(depth result) (in-dict results)])
    (define scores (dict-ref (cv-result-scores result) "test-rmse-mean"))
    (check-equal? (cv-result-folds result) folds)
    (check-equal? (length scores) (add1 (cv-result-best-iteration result)))
    (check-equal? (last scores) (cv-result-best-score result))
    (check-equal? (apply min scores) (cv-result-best-score result))
    (check-true (< (last scores) 70.0) (format "depth ~a" depth)))
  (define best (cdr (best-of results)))
  (check-equal? (booster-boosted-rounds model) (add1 (cv-result-best-iteration best))))
