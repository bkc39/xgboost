#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/dict
                     racket/list
                     racket/math
                     threading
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
         racket/dict
         racket/list
         racket/math
         threading
         xgboost)

(provide importances mean-rmse model model-rmse)

(define patients (load-dataset-table 'diabetes))

(define (select table rows)
  (dataset-table (dataset-table-names table)
                 (for/list ([column (in-vector (dataset-table-columns table))])
                   (map (lambda (row) (vector-ref column row)) rows))))
(define (every-fourth start)
  (range start (dataset-table-row-count patients) 4))

(define test (select patients (every-fourth 0)))
(define valid (select patients (every-fourth 1)))
(define training (select patients (append-map every-fourth '(2 3))))]

The training ends when the error on @racket[valid] has not fallen for 20 rounds:

@chunk[<*>
(define fit
  (xgb-regressor-fit training "response"
                     #:n-estimators 1000
                     #:learning-rate 0.05
                     #:max-depth 3
                     #:eval-set (list (cons valid "response"))
                     #:early-stopping-rounds 20
                     #:verbose-eval #f))
(define model (xgb-regressor-result-booster fit))

(printf "best round: ~a\n" (booster-best-iteration model))]

The predictions use the rounds up to the best. Their error is next to that of the mean:

@chunk[<*>
(define responses (vector->list (dataset-table-column test "response")))
(define (mean values)
  (/ (apply + values) (length values)))
(define (rmse predictions)
  (~> (map (compose1 sqr -) predictions responses) mean sqrt))

(define model-rmse (rmse (xgb-regressor-predict fit test)))
(define mean-rmse (rmse (make-list (length responses) (mean responses))))

(printf "error of the model: ~a\n" model-rmse)
(printf "error of the mean: ~a\n" mean-rmse)]

The importances are in the order of the features. The feature @tt{ltg}, from a blood test,
is the most important:

@chunk[<*>
(define importances
  (sort (map cons
             (booster-feature-names model)
             (xgb-regressor-result-feature-importances fit))
        >
        #:key cdr))

(for ([(feature share) (in-dict importances)])
  (printf "importance of ~a: ~a\n" feature share))]
