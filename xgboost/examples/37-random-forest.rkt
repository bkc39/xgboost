#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag '("ex-random-forest" "Random_forests")]{Random forests}

@margin-note{Source: @filepath{xgboost/examples/37-random-forest.rkt}}

The trees of a random forest do not correct each other. Each one learns from a part of the
rows and features, and the forest predicts their mean. @racket[xgb-rf-classifier-fit] trains
one to tell from which of three cultivars a wine is made. The table @racket['wine] has 13
measurements of each of 178 wines, and its @tt{cultivar} (S. Aeberhard and M. Forina, 1991,
from the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C5PC7J"]{doi:10.24432/C5PC7J}, under CC BY 4.0). Every
fourth wine is kept to test the forest:

@chunk[<*>
(require datasets/core
         racket/list
         xgboost)

(provide accuracy fit)

(define wine (load-dataset-table 'wine))

(define (select rows)
  (dataset-table (dataset-table-names wine)
                 (for/list ([column (in-vector (dataset-table-columns wine))])
                   (map (lambda (row) (vector-ref column row)) rows))))

(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dataset-table-row-count wine))))
(define test (select test-rows))]

The forest has @racket[#:n-estimators] trees for each cultivar, all in one round:

@chunk[<*>
(define fit
  (xgb-rf-classifier-fit (select training-rows) "cultivar" #:n-estimators 200))

(booster-boosted-rounds (xgb-classifier-result-booster fit))]

The result is a classifier like that of @secref["ex-classifier"]. At least 9 of 10
predictions are right:

@chunk[<*>
(define cultivars (vector->list (dataset-table-column test "cultivar")))
(define accuracy
  (/ (count equal? cultivars (xgb-classifier-predict fit test))
     (length cultivars)))

(exact->inexact accuracy)]

@racket[xgb-rf-regressor-fit] predicts numbers. For @racket[train], the number of trees in
each round is the parameter
@hyperlink["https://xgboost.readthedocs.io/en/stable/tutorials/rf.html"]{@tt{num_parallel_tree}},
and with several rounds, forests correct each other.
