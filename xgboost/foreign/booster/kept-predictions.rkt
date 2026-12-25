#lang racket/base

;; A booster keeps its predictions for a DMatrix.  XGBoost does not notice that
;; the base margin in them has changed.  A round with given gradients adds its
;; tree to them, even if they are not of all the rounds before it, and an
;; objective that fits its leaves reads them, even if there are none.
;;
;; Every function that gives XGBoost a booster and a DMatrix calls
;; `follow-margin!` first, or `complete-predictions!` if the gradients are given.

(require ffi/vector
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt"
         (only-in "output-widths.rkt" forget-output-widths!))

(provide follow-margin!
         complete-predictions!
         keep-for-training!
         forget-model!)

(define (follow-margin! who b dm)
  (define margins (booster-impl-margins b))
  (define changes (dmatrix-impl-margin-changes dm))
  (define followed (hash-ref margins dm #f))
  (set-booster-impl-for-training! b #f)
  (unless (eqv? followed changes)
    (when followed
      (xgb-check who (xgb-booster-refresh-predictions/raw b dm)))
    (hash-set! margins dm changes)))

;; XGBoost adds the rounds that are missing, and no others.  After a prediction for
;; training there are none, and to predict again would put back the trees that a
;; dart booster has dropped from it.
(define (complete-predictions! who b dm)
  (define for-training? (kept-for-training? b dm))
  (follow-margin! who b dm)
  (unless for-training?
    (xgb-probe who (xgb-booster-predict/raw b 'margin 0 0 dm #f (make-f32vector 0)))))

;; XGBoost keeps predictions by OS thread, so another thread may have none.
(define (keep-for-training! b dm)
  (set-booster-impl-for-training! b (map make-weak-box (list dm (current-thread)))))

(define (kept-for-training? b dm)
  (equal? (map weak-box-value (or (booster-impl-for-training b) '()))
          (list dm (current-thread))))

(define (forget-model! b)
  (set-booster-impl-for-training! b #f)
  (forget-output-widths! b))
