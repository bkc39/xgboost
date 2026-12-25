#lang racket/base

;; A small regression problem, boosters trained on it, and its rows in every
;; layout that is predicted in place.

(require (only-in ffi/vector f32vector f32vector-ref list->f32vector list->u32vector u64vector)
         (only-in racket/dict in-dict)
         "../foreign.rkt")

(provide in-place
         on-data
         regression-features
         regression-labels
         train-booster)

;; The fixture of the gtests: 8 rows of 3 features, label ≈ 2*x0 + x1 - x2.
(define (regression-features)
  (f32vector 1.0 2.0 0.5 2.0 1.0 1.5 3.0 0.5 0.0
             0.5 3.0 2.0 4.0 2.0 1.0 1.5 1.5 0.5
             2.5 3.5 1.5 0.0 1.0 0.0))

(define (regression-labels)
  (f32vector 3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0))

;; Returns the booster and its DMatrix.
(define (train-booster #:params [params '()]
                       #:rounds [rounds 4]
                       #:labels [labels (regression-labels)])
  (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
  (dmatrix-set-float-info! dtrain "label" labels)
  (define b (booster-create (list dtrain)))
  (booster-set-param! b "verbosity" "0")
  (for ([(key value) (in-dict params)])
    (booster-set-param! b key value))
  (for ([iter (in-range rounds)])
    (booster-update-one-iter! b iter dtrain))
  (values b dtrain))

;; `predict` with these arguments after its first, and with any keywords.
(define (on-data predict . data)
  (make-keyword-procedure
   (lambda (kws args b)
     (keyword-apply predict kws args b data))))

(define columns
  (let ([cells (regression-features)])
    (for/list ([c (in-range 3)])
      (list->f32vector (for/list ([r (in-range 8)])
                         (f32vector-ref cells (+ (* 3 r) c)))))))

(define in-place
  (hash "dense" (on-data booster-predict-from-dense (regression-features) 8 3)
        "CSR" (on-data booster-predict-from-csr
                       (u64vector 0 3 6 9 12 15 18 21 24)
                       (list->u32vector (for*/list ([_r (in-range 8)] [c (in-range 3)]) c))
                       (regression-features)
                       3)
        "columnar" (on-data booster-predict-from-columnar columns)))
