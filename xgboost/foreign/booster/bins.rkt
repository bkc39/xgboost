#lang racket/base

;; Whether a quantile DMatrix keeps apart what the trees of a booster do.  XGBoost has only
;; the lower edge of the bin of a value there, and scores the row wrongly, without an error,
;; if a split is inside the bin.
;;
;; To look for such a split reads the model.  A booster has a table of the `cuts` of the
;; matrices that are known to have none, and a new one after each round and each load: what
;; is found while the trees change gets into a table that no later call looks into.  A round
;; on a matrix of the table adds only splits between its bins.

(require (only-in ffi/vector f32vector->list u64vector->list)
         (only-in racket/match match match-define)
         "../dmatrix/ops.rkt"
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt")

(provide forget-bins!
         known-bins?
         share-cuts!
         split-in-bin
         trained-on-known-bins!)

(define (known-bins? b dm)
  (and (quantile-dmatrix-impl? dm)
       (hash-ref (booster-impl-bins b) (quantile-dmatrix-impl-cuts dm) #f)))

(define (forget-bins! b)
  (set-booster-impl-bins! b (make-weak-hasheq)))

(define (trained-on-known-bins! b dm)
  (forget-bins! b)
  (hash-set! (booster-impl-bins b) (quantile-dmatrix-impl-cuts dm) #t))

;; -> #f, or a pair: the feature that the first such split of the rounds is on, and the
;; number that it is at, or 'categories where the matrix has numbers.
(define (split-in-bin who b dm #:rounds [rounds '(0 . 0)])
  (define known (booster-impl-bins b))
  (define cuts (quantile-dmatrix-impl-cuts dm))
  (define (find first-round end)
    (define-values (kind feature value)
      (xgb-check who (xgb-booster-find-split-in-bin/raw b first-round end dm)))
    (match kind
      ['none #f]
      ['numbers (cons feature value)]
      ['categories (cons feature 'categories)]))
  (define (find-in-any)
    (and (positive? (xgb-check who (xgb-booster-boosted-rounds/raw b)))
         (find 0 0)))
  (cond
    [(hash-ref known cuts #f) #f]
    [(find-in-any)
     => (lambda (found)
          (match-define (cons first-round end) rounds)
          (if (equal? rounds '(0 . 0)) found (find first-round end)))]
    [else
     (hash-set! known cuts #t)
     #f]))

(define (same-cuts? dm other)
  (define (cuts-of matrix)
    (define-values (starts edges) (dmatrix-get-quantile-cut matrix))
    (list (u64vector->list starts) (f32vector->list edges)))
  (equal? (cuts-of dm) (cuts-of other)))

;; If the bins of `other` are those of `dm`, from then on it is known without a look at them.
(define (share-cuts! dm other)
  (when (and (quantile-dmatrix? dm)
             (quantile-dmatrix? other)
             (not (eq? (quantile-dmatrix-impl-cuts dm) (quantile-dmatrix-impl-cuts other)))
             (same-cuts? dm other))
    (set-quantile-dmatrix-impl-cuts! other (quantile-dmatrix-impl-cuts dm))))
