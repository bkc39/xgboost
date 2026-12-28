#lang scribble/lp2

@(require (for-label datasets/core
                     ffi/vector
                     racket/base
                     racket/list
                     threading
                     xgboost))

@section[#:tag '("ex-callbacks" "ex-custom-objective")]{A loss of your own}

@margin-note{Source: @filepath{xgboost/examples/31-callbacks.rkt}}

Sometimes a prediction that is too low costs more than one that is too high. This program
trains on such a cost, for the patients of @secref["ex-regressor"]. Of every four patients, one
is for the test and one for the evaluation set:

@chunk[<*>
(require datasets/core
         ffi/vector
         racket/list
         threading
         xgboost)

(provide by-cost by-square shortfalls test-cost)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define (part . places)
  (dmatrix-slice patients
                 (filter (lambda (row) (memv (modulo row 4) places))
                         (range (dmatrix-rows patients)))))
(define dtest (part 0))
(define dvalid (part 1))
(define dtrain (part 2 3))]

The square of an error counts nine times if the prediction is too low. The objective returns
the derivatives of half that cost, and the metric is the mean cost:

@chunk[<*>
(define (weight error)
  (if (negative? error) 9.0 1.0))
(define (errors scores dm)
  (map - (f32vector->list scores) (dmatrix-label dm)))

(define (cost-derivatives scores dm)
  (define es (errors scores dm))
  (define weights (map weight es))
  (values (map * weights es) weights))

(define (mean values)
  (/ (apply + values) (length values)))
(define (cost scores dm)
  (define es (errors scores dm))
  (cons "cost" (mean (map * (map weight es) es es))))]

The callback stops the training by that metric and keeps the rounds up to the best. The
second model has the same metric, but learns by the plain squared error:

@chunk[<*>
(define (train-with objective)
  (train dtrain
         #:rounds 1000
         #:max-depth 1
         #:eta 0.05
         #:objective-fn objective
         #:metric-fn cost
         #:evals (list (cons "valid" dvalid))
         #:callbacks
         (list (early-stopping #:rounds 20 #:metric-name "cost" #:save-best? #t))
         #:verbose-eval #f))

(define by-cost (train-with cost-derivatives))
(define by-square (train-with #f))]

The first model has the lower cost for the test patients, and predicts too little for fewer of
them:

@chunk[<*>
(define (test-cost model)
  (~> (predict model dtest #:as 'f32vector) (cost dtest) cdr))
(define (shortfalls model)
  (count < (predict model dtest) (dmatrix-label dtest)))

(define (report objective model)
  (printf "trained on the ~a: cost ~a, too low for ~a patients\n"
          objective
          (test-cost model)
          (shortfalls model)))

(report "cost" by-cost)
(report "squared error" by-square)]
