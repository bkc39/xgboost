#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     racket/math
                     xgboost))

@section[#:tag '("ex-regressor" "ex-train-regression" "ex-train-with-eval" "ex-root-api")]{Regression that stops early}

@margin-note{Source: @filepath{xgboost/examples/35-regressor.rkt}}

With few rows, a model soon learns the noise in them. @racket[xgb-regressor-fit] watches an
evaluation set, and stops when more rounds no longer help. The table @racket['diabetes] has
ten features of 442 patients, and in @tt{response} how far the disease went in a year
(B. Efron and others, @italic{Least Angle Regression}, 2004, from the R package @tt{lars},
under GPL-2). Of every four patients, one is kept for the test and one for the evaluation
set:

@chunk[<*>
(require datasets/core
         racket/list
         racket/math
         xgboost)

(provide error error-of-mean importances)

(define patients (load-dataset-table 'diabetes))

(define (select . places)
  (define rows
    (filter (lambda (row) (memv (modulo row 4) places))
            (range (dataset-table-row-count patients))))
  (dataset-table (dataset-table-names patients)
                 (for/list ([column (in-vector (dataset-table-columns patients))])
                   (map (lambda (row) (vector-ref column row)) rows))))

(define test (select 0))
(define valid (select 1))]

The training ends when the error on @racket[valid] has not fallen for 20 rounds:

@chunk[<*>
(define fit
  (xgb-regressor-fit (select 2 3) "response"
                     #:n-estimators 1000
                     #:learning-rate 0.05
                     #:max-depth 3
                     #:eval-set (list (cons valid "response"))
                     #:early-stopping-rounds 20
                     #:verbose-eval #f))
(define model (xgb-regressor-result-booster fit))

(booster-best-iteration model)]

The predictions use the rounds up to the best. Their error is next to that of the mean:

@chunk[<*>
(define responses (vector->list (dataset-table-column test "response")))
(define mean (/ (apply + responses) (length responses)))

(define (rmse predictions)
  (sqrt (/ (apply + (map (compose1 sqr -) predictions responses))
           (length responses))))
(define error (rmse (xgb-regressor-predict fit test)))
(define error-of-mean (rmse (make-list (length responses) mean)))

(list error error-of-mean)]

The importances are in the order of the features. The feature @tt{ltg}, from a blood test,
is the most important:

@chunk[<*>
(define importances
  (sort (map cons
             (booster-feature-names model)
             (xgb-regressor-result-feature-importances fit))
        >
        #:key cdr))

importances]
