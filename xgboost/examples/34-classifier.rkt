#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag '("ex-classifier" "ex-train-classifier" "ex-train-multiclass" "ex-iris" "ex-get-started")]{Classification}

@margin-note{Source: @filepath{xgboost/examples/34-classifier.rkt}}

@racket[xgb-classifier-fit] takes labels of any kind, here the names of three species of
iris, and predicts such labels. The table @racket['iris] has four measurements of each of
150 flowers (R. Fisher, 1936, from the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C56C76"]{doi:10.24432/C56C76}, under CC BY 4.0). Every
fourth flower is kept to test the classifier:

@chunk[<*>
(require datasets/core
         racket/list
         xgboost)

(provide accuracy confusion fit predicted probabilities)

(define iris (load-dataset-table 'iris))

(define (select table rows)
  (dataset-table (dataset-table-names table)
                 (for/list ([column (in-vector (dataset-table-columns table))])
                   (map (lambda (row) (vector-ref column row)) rows))))

(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dataset-table-row-count iris))))
(define test (select iris test-rows))]

The labels are a column of the table, and the other columns are the features:

@chunk[<*>
(define fit
  (xgb-classifier-fit (select iris training-rows) "species"
                      #:n-estimators 50
                      #:learning-rate 0.1
                      #:max-depth 3))]

At least 9 of 10 predictions are right. @racket[confusion] counts each pair of a species and
its prediction:

@chunk[<*>
(define species (vector->list (dataset-table-column test "species")))
(define predicted (xgb-classifier-predict fit test))

(define accuracy (/ (count equal? species predicted) (length species)))
(define confusion
  (for/fold ([counts (hash)]) ([pair (in-list (map cons species predicted))])
    (hash-update counts pair add1 0)))

(printf "accuracy: ~a\n" (exact->inexact accuracy))
(printf "species and prediction: ~a\n" confusion)]

The probabilities of each flower are in the order of the classes:

@chunk[<*>
(define probabilities (xgb-classifier-predict-proba fit test))

(printf "classes: ~a\n" (xgb-classifier-result-classes fit))
(printf "probabilities of the first flower: ~a\n" (first probabilities))]
