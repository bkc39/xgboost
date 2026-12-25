#lang racket/base

;; A booster keeps its predictions for a DMatrix, by OS thread.  XGBoost does not
;; notice that the base margin in them has changed.  A round with given gradients
;; adds its tree to them, even if they are not of all the rounds before it, and an
;; objective that fits its leaves reads them, even if there are none.
;;
;; Every function that gives XGBoost a booster and a DMatrix calls one of
;;
;;   follow-margin!         the call leaves the kept predictions as they are
;;   start-use!             it changes them; `keep-all!` if they are then complete
;;   complete-predictions!  a round with given gradients follows

(require ffi/vector
         "../error.rkt"
         "../raw/booster.rkt"
         "../raw/os-thread.rkt"
         "../structs.rkt"
         (only-in "output-widths.rkt" forget-output-widths! learn-output-width!))

(provide follow-margin!
         start-use!
         keep-all!
         complete-predictions!
         train!
         change-params!
         replace-model!)

;; XGBoost may forget predictions for the 65th DMatrix, so from the 64th on only
;; the last use counts.  A DMatrix that is used in two threads counts twice.
(define safe-entries 63)

;; What the last use of a DMatrix found.  `width` is the number of values for a row
;; if the predictions that it left are of all the rounds, or else #f.  A use that
;; another thread has replaced is in no table, and its width has no effect.
(struct use (margin-changes thread model params entries [width #:mutable]) #:authentic)

(define (last-use b dm)
  (hash-ref (booster-impl-uses b) dm #f))

(define (follow-margin! who b dm)
  (define last (last-use b dm))
  (define changes (dmatrix-impl-margin-changes dm))
  (when (and last (not (= (use-margin-changes last) changes)))
    (set-use-width! last #f)
    (xgb-check who (xgb-booster-refresh-predictions/raw b dm))
    (add-use! b dm changes))
  changes)

(define (start-use! who b dm)
  (add-use! b dm (follow-margin! who b dm)))

(define (add-use! b dm margin-changes)
  (define last (last-use b dm))
  (define thread (os-thread))
  (define entries (booster-impl-entries b))
  (define kept? (and last (= thread (use-thread last)) (<= entries safe-entries)))
  (define now-entries (if kept? entries (add1 entries)))
  (define new
    (use margin-changes thread (booster-impl-model b) (booster-impl-params b) now-entries #f))
  (set-booster-impl-entries! b now-entries)
  (hash-set! (booster-impl-uses b) dm new)
  new)

(define (keep-all! u width)
  (when (= (os-thread) (use-thread u))
    (set-use-width! u width)))

;; XGBoost adds the rounds that are missing, but for a dart booster it predicts from
;; every tree again, and so puts back those that a prediction for training dropped.
(define (complete-predictions! who b dm)
  (define complete? (complete-use? who b dm (last-use b dm)))
  (start-use! who b dm)
  (unless complete?
    (xgb-probe who (xgb-booster-predict/raw b 'margin 0 0 dm #f (make-f32vector 0)))))

(define (complete-use? who b dm last)
  (define entries (booster-impl-entries b))
  (and last
       (use-width last)
       (= (use-margin-changes last) (dmatrix-impl-margin-changes dm))
       (= (use-thread last) (os-thread))
       (= (use-model last) (booster-impl-model b))
       (or (<= entries safe-entries) (= entries (use-entries last)))
       (has-rounds? who b)
       (or (= (use-params last) (booster-impl-params b))
           (= (use-width last) (learn-output-width! who b 'margin)))))

;; Without rounds a use of another DMatrix may change the number of outputs, and
;; there are no trees to drop.
(define (has-rounds? who b)
  (or (booster-impl-rounds? b)
      (positive? (xgb-check who (xgb-booster-boosted-rounds/raw b)))))

;; Each of these counts before and after the native call, as another thread may use
;; the booster in between.  `raw` returns the status.
(define (train! b raw)
  (count-model! b)
  (define status (raw))
  (count-model! b)
  (set-booster-impl-rounds?! b (eqv? status xgb-ok))
  status)

(define (replace-model! b raw)
  (define (forget!)
    (count-model! b)
    (forget-output-widths! b))
  (forget!)
  (begin0 (raw)
          (forget!)))

(define (change-params! b raw)
  (define (forget!)
    (set-booster-impl-params! b (add1 (booster-impl-params b)))
    (set-booster-impl-rounds?! b #f)
    (forget-output-widths! b))
  (forget!)
  (begin0 (raw)
          (forget!)))

(define (count-model! b)
  (set-booster-impl-model! b (add1 (booster-impl-model b)))
  (set-booster-impl-rounds?! b #f))
