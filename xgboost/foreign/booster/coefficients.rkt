#lang racket/base

;; A linear model gets its coefficients in its first round, or as zeros in its first prediction.
;; XGBoost checks for them only in the feature score: without them, a dump reads invalid memory.

(require (only-in ffi/vector f32vector u64vector)
         (only-in "../error.rkt" status-or-size-ok?)
         (only-in "../raw/booster.rkt" xgb-booster-feature-score/raw)
         (only-in "kept-predictions.rkt" initialized? rounds?))

(provide has-coefficients?
         no-coefficients?)

;; Always true for a booster of trees.
(define (has-coefficients? b)
  (define-values (status _features _count _dims _scores)
    (xgb-booster-feature-score/raw b
                                   "{\"importance_type\":\"weight\"}"
                                   0 #""
                                   0 (u64vector)
                                   0 (f32vector)))
  (status-or-size-ok? status))

(define (no-coefficients? b)
  (and (not (rounds? b)) (initialized? b) (not (has-coefficients? b))))
