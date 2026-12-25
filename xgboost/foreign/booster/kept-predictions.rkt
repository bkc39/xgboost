#lang racket/base

;; A booster keeps its predictions for a DMatrix.  XGBoost does not notice that
;; the base margin in them has changed.  A round with given gradients reads them
;; and adds its tree to them, even if they are not of all the rounds before it, or
;; if there are none: then an objective that fits its leaves reads outside of them.
;;
;; Every function that gives XGBoost a booster and a DMatrix calls
;; `follow-margin!` first.

(require ffi/vector
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt")

(provide follow-margin!
         complete-predictions!
         outdate-predictions!
         keep-whole!
         keep-part!)

(define (follow-margin! who b dm)
  (define changes (dmatrix-impl-margin-changes dm))
  (define k (hash-ref! (booster-impl-kept b) dm (lambda () (kept changes 'part))))
  (unless (eqv? (kept-margin-changes k) changes)
    (xgb-check who (xgb-booster-refresh-predictions/raw b dm))
    (set-kept-margin-changes! k changes)))

;; XGBoost adds the rounds that are missing, and no others.
(define (complete-predictions! who b dm)
  (unless (eqv? (kept-round (hash-ref (booster-impl-kept b) dm)) (booster-impl-round b))
    (xgb-probe who (xgb-booster-predict/raw b 'margin 0 0 dm #f (make-f32vector 0)))))

;; For a round of training, and where XGBoost forgets the predictions.
(define (outdate-predictions! b)
  (set-booster-impl-round! b (add1 (booster-impl-round b))))

(define (keep-whole! b dm)
  (set-kept-round! (hash-ref (booster-impl-kept b) dm) (booster-impl-round b)))

(define (keep-part! b dm)
  (set-kept-round! (hash-ref (booster-impl-kept b) dm) 'part))
