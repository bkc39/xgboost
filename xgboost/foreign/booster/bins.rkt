#lang racket/base

;; Whether a quantile DMatrix keeps apart what the trees of a booster do.  XGBoost has only
;; the lower edge of the bin of a value there, and scores the row wrongly, without an error,
;; if a split is inside the bin.
;;
;; To look for such a split reads the model.  A booster has a table of the `cuts` of the
;; matrices that are known to have none, and a new one after each round, each load and each
;; change to another kind of booster: what is found meanwhile gets into a table that no later
;; call looks into.  A round on a matrix of the table adds only splits between its bins.

(require (only-in ffi/vector f32vector->list f32vector-ref u64vector->list)
         (only-in racket/match match match-define match*)
         "../dmatrix/ops.rkt"
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt")

(provide forget-bins!
         known-bins?
         missing-edge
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

(define (own-cuts? dm other)
  (not (eq? (quantile-dmatrix-impl-cuts dm) (quantile-dmatrix-impl-cuts other))))

(define (same-cuts? dm other)
  (define (cuts-of matrix)
    (define-values (starts edges) (dmatrix-get-quantile-cut matrix))
    (list (u64vector->list starts) (f32vector->list edges)))
  (equal? (cuts-of dm) (cuts-of other)))

;; If the bins of `other` are those of `dm`, from then on it is known without a look at them.
(define (share-cuts! dm other)
  (when (and (quantile-dmatrix? dm)
             (quantile-dmatrix? other)
             (own-cuts? dm other)
             (same-cuts? dm other))
    (set-quantile-dmatrix-impl-cuts! other (quantile-dmatrix-impl-cuts dm))))

;; edges: from below.
(define (first-not-in needed edges)
  (match* (needed edges)
    [('() _) #f]
    [((cons edge _) '()) edge]
    [((cons edge more) (cons other above))
     (cond
       [(< edge other) edge]
       [(= edge other) (first-not-in more above)]
       [else (first-not-in needed above)])]))

;; These are of one feature.  Only edges of numbers begin at -inf.  The last is above every
;; value: a split at it asks only whether a row has one.
(define (missing-inner-edge needed edges)
  (match* (needed edges)
    [((list -inf.0 inner ... _) (cons -inf.0 above)) (first-not-in inner above)]
    [(_ _) #f]))

;; Whether training on `dm` may bring a split inside a bin of `other`. -> #f, or a pair: the
;; first feature with an edge between its bins in `dm` that is none in `other`, and the edge.
(define (missing-edge dm other)
  (define (edges-by-feature matrix)
    (define-values (starts edges) (dmatrix-get-quantile-cut matrix))
    (define offsets (u64vector->list starts))
    (for/list ([from (in-list offsets)]
               [to (in-list (cdr offsets))])
      (for/list ([i (in-range from to)])
        (f32vector-ref edges i))))
  (and (quantile-dmatrix? dm)
       (quantile-dmatrix? other)
       (own-cuts? dm other)
       (for/or ([feature (in-naturals)]
                [needed (in-list (edges-by-feature dm))]
                [edges (in-list (edges-by-feature other))])
         (define edge (missing-inner-edge needed edges))
         (and edge (cons feature edge)))))
