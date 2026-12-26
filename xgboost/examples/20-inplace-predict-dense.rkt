#lang scribble/lp2

@(require (for-label datasets/core
                     ffi/vector
                     racket/base
                     racket/list
                     threading
                     xgboost))

@section[#:tag '("ex-inplace-dense" "ex-inplace-csr" "ex-inplace-columnar")]{A model in a server}

@margin-note{Source: @filepath{xgboost/examples/20-inplace-predict-dense.rkt}}

A server loads a model once, and then answers requests of a few rows.
@racket[inplace-predict] does so without a DMatrix. The model is of the patients of
@secref["ex-regressor"], and its bytes stand for the file that the server reads:

@chunk[<*>
(require datasets/core
         ffi/vector
         racket/list
         threading
         xgboost)

(provide expected from-columns from-rows from-sparse)

(define patients (load-dataset-table 'diabetes))
(define trained
  (train patients #:labels "response" #:rounds 50 #:max-depth 3 #:eta 0.1))
(define model (model-bytes->booster (booster->model-bytes trained)))]

A request has the features in the order of the model:

@chunk[<*>
(define by-column
  (for/list ([name (in-list (booster-feature-names model))])
    (~> (dataset-table-column patients name) vector->list (take 3))))
(define request (apply map list by-column))

(define from-rows (inplace-predict model request))
(printf "predictions: ~a\n" from-rows)]

Data that is already in columns, or in compressed sparse rows, needs no change of layout:

@chunk[<*>
(define (floats numbers)
  (list->f32vector (map exact->inexact numbers)))

(define from-columns (inplace-predict-columns model (map floats by-column)))

(define width (length by-column))
(define from-sparse
  (inplace-predict-csr model
                       (u64vector 0 width (* 2 width) (* 3 width))
                       (list->u32vector (append* (make-list 3 (range width))))
                       (floats (append* request))
                       width))]

All give what @racket[predict] gives:

@chunk[<*>
(define expected
  (take (predict trained patients #:columns (booster-feature-names trained)) 3))

(printf "all equal: ~a\n"
        (andmap (lambda (answer) (equal? answer expected))
                (list from-rows from-columns from-sparse)))]
