#lang scribble/lp2

@(require (for-label (only-in datasets/core load-dataset-table)
                     racket/base
                     racket/list
                     racket/math
                     xgboost))

@section[#:tag "ex-regressor"]{A regressor that stops in time}

How far a diabetes has gone after a year, from ten measures of 442 patients. There are
few patients for so noisy a number, so @racket[xgb-regressor-fit] watches an evaluation
set, and stops when more rounds no longer help.

@chunk[<r35-require>
(require (only-in datasets/core
                  dataset-table
                  dataset-table-column
                  dataset-table-names
                  dataset-table-row-count
                  load-dataset-table)
         racket/list
         racket/math
         xgboost)]

@chunk[<r35-provide>
(provide run-example)]

@bold{The data.} Of every four patients, one is held out and one is for the evaluation
set:

@chunk[<r35-data>
  (define diabetes (load-dataset-table 'diabetes))
  (define (select . remainders)
    (define rows
      (filter (lambda (i) (memv (modulo i 4) remainders))
              (range (dataset-table-row-count diabetes))))
    (dataset-table (dataset-table-names diabetes)
                   (for/list ([name (in-list (dataset-table-names diabetes))])
                     (define column (dataset-table-column diabetes name))
                     (for/list ([i (in-list rows)])
                       (vector-ref column i)))))
  (define test (select 0))
  (define valid (select 1))]

@bold{Training.} An evaluation set is a pair of data and its targets, which may be a
column too. Training ends when its error has not fallen for 20 rounds:

@chunk[<r35-train>
  (define fit
    (xgb-regressor-fit (select 2 3) "response"
                       #:n-estimators 1000
                       #:learning-rate 0.05
                       #:max-depth 3
                       #:eval-set (list (cons valid "response"))
                       #:early-stopping-rounds 20
                       #:verbose-eval #f))
  (define model (xgb-regressor-result-booster fit))]

@bold{Predicting.} The rounds after the best one are not used. The error is that of the
patients held out, next to the error of the mean alone:

@chunk[<r35-predict>
  (define responses (vector->list (dataset-table-column test "response")))
  (define (rmse predictions)
    (sqrt (/ (for/sum ([prediction (in-list predictions)] [response (in-list responses)])
               (sqr (- prediction response)))
             (length responses))))
  (define mean (/ (apply + responses) (length responses)))]

@bold{What counts.} The importances are in the order of the features:

@chunk[<r35-importances>
  (define importances
    (sort (map cons
               (booster-feature-names model)
               (xgb-regressor-result-feature-importances fit))
          >
          #:key cdr))]

@chunk[<r35-run>
(define (run-example)
  <r35-data>
  <r35-train>
  <r35-predict>
  <r35-importances>
  (hash 'best-round (booster-best-iteration model)
        'rounds (booster-boosted-rounds model)
        'rmse (rmse (xgb-regressor-predict fit test))
        'rmse-of-the-mean (rmse (make-list (length responses) mean))
        'importances importances))]

@chunk[<*>
  <r35-require>
  <r35-provide>
  <r35-run>]
