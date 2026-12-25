#lang racket/base

;; A booster keeps its predictions for a DMatrix, and XGBoost does not notice
;; that the base margin in them has changed.  Every function that gives XGBoost
;; a booster and a DMatrix calls `follow-margin!` first.

(require "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt")

(provide follow-margin!)

(define (follow-margin! who b dm)
  (define margins (booster-impl-margins b))
  (define changes (dmatrix-impl-margin-changes dm))
  (define followed (hash-ref margins dm #f))
  (unless (eqv? followed changes)
    (when followed
      (xgb-check who (xgb-booster-refresh-predictions/raw b dm)))
    (hash-set! margins dm changes)))
