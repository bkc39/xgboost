#lang scribble/lp2

@(require (for-label (only-in datasets/core load-dataset-table)
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag "ex-random-forest"]{A random forest of wines}

The trees of a random forest do not correct each other: each sees some of the rows and
features, and they vote. @racket[xgb-rf-classifier-fit] trains one in a single round, here
beside the boosted trees of @racket[xgb-classifier-fit].

@chunk[<r37-require>
(require (only-in datasets/core
                  dataset-table
                  dataset-table-column
                  dataset-table-columns
                  dataset-table-names
                  dataset-table-row-count
                  load-dataset-table)
         racket/list
         xgboost)]

@chunk[<r37-provide>
(provide run-example)]

@bold{The data.} Thirteen measures of 178 wines, and the @tt{cultivar} each is made from.
Every fourth wine is held out:

@chunk[<r37-data>
  (define wine (load-dataset-table 'wine))
  (define (select rows)
    (dataset-table (dataset-table-names wine)
                   (for/list ([column (in-vector (dataset-table-columns wine))])
                     (for/list ([i (in-list rows)])
                       (vector-ref column i)))))
  (define-values (test-rows train-rows)
    (partition (lambda (i) (zero? (modulo i 4)))
               (range (dataset-table-row-count wine))))
  (define training (select train-rows))
  (define test (select test-rows))]

@bold{Training.} A forest has @racket[#:n-estimators] trees for each cultivar:

@chunk[<r37-train>
  (define forest (xgb-rf-classifier-fit training "cultivar" #:n-estimators 200))
  (define boosted (xgb-classifier-fit training "cultivar" #:n-estimators 50))]

@bold{Predicting.} The result is a classifier, like that of the boosted trees:

@chunk[<r37-predict>
  (define cultivars (vector->list (dataset-table-column test "cultivar")))
  (define (accuracy fit)
    (/ (count equal? (xgb-classifier-predict fit test) cultivars)
       (length cultivars)))]

@chunk[<r37-run>
(define (run-example)
  <r37-data>
  <r37-train>
  <r37-predict>
  (define (rounds fit)
    (booster-boosted-rounds (xgb-classifier-result-booster fit)))
  (hash 'forest-accuracy (accuracy forest)
        'boosted-accuracy (accuracy boosted)
        'forest-rounds (rounds forest)
        'boosted-rounds (rounds boosted)))]

@chunk[<*>
  <r37-require>
  <r37-provide>
  <r37-run>]
