#lang racket/base

;; A booster keeps its predictions for a DMatrix, by OS thread.  XGBoost does not
;; notice that the base margin in them has changed.  A round with given gradients
;; adds its tree to them, even if they are not of all the rounds before it, and an
;; objective that fits its leaves reads them, even if there are none.
;;
;; Every function that gives XGBoost a booster and a DMatrix calls one of
;;
;;   follow-margin!         the call leaves the kept predictions as they are
;;   start-use!             it changes them; `end-use!` when it has returned, and
;;                          `part-used!` at once if it is for a part of the rounds
;;   complete-predictions!  a round with given gradients follows

(require (only-in ffi/unsafe make-late-weak-box)
         ffi/vector
         (only-in racket/list take)
         "../error.rkt"
         "../raw/booster.rkt"
         (only-in "../raw/dmatrix.rkt" DMatrix?)
         "../raw/os-thread.rkt"
         "../structs.rkt"
         (only-in "derived.rkt" change-info!)
         (only-in "output-widths.rkt" forget-output-widths! learn-output-width!))

(provide follow-margin!
         start-use!
         end-use!
         part-used!
         keep-cache!
         complete-predictions!
         train!
         change-params!
         replace-model!)

;; What XGBoost keeps predictions for, newest first: a DMatrix in an OS thread.  In
;; include/xgboost/cache.h a use drops the DMatrices that are freed, and then, if there
;; are 64 left, all but the newest 31.
(define max-entries 64)
(define entries-after-clearing 31)

;; `state` is 'new until the native call has returned, then 'kept.  It is 'unsure if
;; that call failed, or if XGBoost may have cleared at another time than `clear` does.
(struct entry (handle thread [state #:mutable]) #:authentic)

(define (live? e)
  (DMatrix? (weak-box-value (entry-handle e))))

(define (kept? e)
  (eq? (entry-state e) 'kept))

(define (unsure e)
  (entry (entry-handle e) (entry-thread e) 'unsure))

(define (clear entries)
  (define live (filter live? entries))
  (cond
    [(< (length live) max-entries) live]
    [(andmap kept? live) (take live entries-after-clearing)]
    [else (map unsure live)]))

(define (enter! b dm)
  (define entries (booster-impl-entries b))
  (define handle (dmatrix-impl-handle dm))
  (define thread (os-thread))
  (define (same? e)
    (and (= (entry-thread e) thread) (eq? (weak-box-value (entry-handle e)) handle)))
  (let retry ()
    (define before (unbox entries))
    (define others (clear before))
    (define found (findf same? others))
    (define e (or found (entry (make-late-weak-box handle) thread 'new)))
    (cond
      [(not (box-cas! entries before (if found others (cons e others)))) (retry)]
      [else
       (when (and found (eq? (entry-state e) 'new))
         (set-entry-state! e 'unsure))
       e])))

(define (entered! e)
  (when (and (eq? (entry-state e) 'new) (= (entry-thread e) (os-thread)))
    (set-entry-state! e 'kept)))

(define (keep-cache! b)
  (for ([dm (in-list (booster-impl-cache b))])
    (entered! (enter! b dm))))

;; What the last use of a DMatrix found.  `width` is the number of values for a row
;; if the predictions that it left are of all the rounds, or else #f.  A use that
;; another thread has replaced is in no table, and its width has no effect.
(struct use (margin-changes entry model params [width #:mutable]) #:authentic)

(define (last-use b dm)
  (hash-ref (booster-impl-uses b) dm #f))

(define (here? u)
  (= (entry-thread (use-entry u)) (os-thread)))

(define (follow-margin! who b dm)
  (define last (last-use b dm))
  (define changes (dmatrix-impl-margin-changes dm))
  (unless (or (not last) (and (= (use-margin-changes last) changes) (here? last)))
    (set-use-width! last #f)
    (define e (enter! b dm))
    (xgb-check who (xgb-booster-refresh-predictions/raw b dm))
    (entered! e)
    (add-use! b dm changes e))
  changes)

(define (start-use! who b dm)
  (define changes (follow-margin! who b dm))
  (add-use! b dm changes (enter! b dm)))

(define (add-use! b dm margin-changes e)
  (define new (use margin-changes e (booster-impl-model b) (booster-impl-params b) #f))
  (hash-set! (booster-impl-uses b) dm new)
  new)

;; `width` is #f if the predictions are not of all the rounds.
(define (end-use! u width)
  (entered! (use-entry u))
  (when (here? u)
    (set-use-width! u width)))

;; Another thread may have used the DMatrix since the use for a part started.
(define (part-used! b dm)
  (set-use-width! (last-use b dm) #f))

;; XGBoost adds the rounds that are missing, but for a dart booster it predicts from
;; every tree again, and so puts back those that a prediction for training dropped.
;; It refuses gradients for another number of outputs, and then has lost nothing.
(define (complete-predictions! who b dm outputs)
  (define last (last-use b dm))
  (define complete? (complete-use? who b dm last))
  (when complete?
    (define width (learn-output-width! who b 'margin))
    (unless (= outputs width)
      (error who "expected gradients for ~a outputs, got them for ~a" width outputs)))
  (define now (start-use! who b dm))
  (unless (and complete? (eq? (use-entry now) (use-entry last)))
    (xgb-probe who (xgb-booster-predict/raw b 'margin 0 0 dm #f (make-f32vector 0)))
    (end-use! now #f)))

(define (complete-use? who b dm last)
  (and last
       (use-width last)
       (here? last)
       (= (use-margin-changes last) (dmatrix-impl-margin-changes dm))
       (= (use-model last) (booster-impl-model b))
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
  (define status (change-info! b raw))
  (define entries (booster-impl-entries b))
  (set-box! entries (if (eqv? status xgb-ok) '() (map unsure (unbox entries))))
  (forget!)
  status)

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
