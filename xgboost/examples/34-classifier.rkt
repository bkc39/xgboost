#lang scribble/lp2

@(require (for-label (only-in datasets/core load-dataset-table)
                     racket/base
                     racket/file
                     racket/list
                     xgboost))

@section[#:tag "ex-classifier"]{A classifier of species}

@racket[xgb-classifier-fit] trains on labels as the data has them, here the names of
three species of iris. It chooses the objective, and remembers which class is which.

@chunk[<r34-require>
(require (only-in datasets/core
                  dataset-table
                  dataset-table-column
                  dataset-table-names
                  dataset-table-row-count
                  load-dataset-table)
         racket/file
         racket/list
         xgboost)]

@chunk[<r34-provide>
(provide run-example)]

@bold{The data.} Four measures of 150 flowers and their @tt{species}, in order of the
species. Every fourth flower is held out:

@chunk[<r34-data>
  (define iris (load-dataset-table 'iris))
  (define (select rows)
    (dataset-table (dataset-table-names iris)
                   (for/list ([name (in-list (dataset-table-names iris))])
                     (define column (dataset-table-column iris name))
                     (for/list ([i (in-list rows)])
                       (vector-ref column i)))))
  (define-values (test-rows train-rows)
    (partition (lambda (i) (zero? (modulo i 4)))
               (range (dataset-table-row-count iris))))
  (define test (select test-rows))]

@bold{Training.} The labels are a column of the table, which is then not a feature:

@chunk[<r34-train>
  (define fit
    (xgb-classifier-fit (select train-rows) "species"
                        #:n-estimators 50
                        #:learning-rate 0.1
                        #:max-depth 3))]

@bold{Predicting.} A prediction is a label. The columns are found by their names, so the
table may still have its species:

@chunk[<r34-predict>
  (define predicted (xgb-classifier-predict fit test))
  (define accuracy
    (/ (for/sum ([label (in-list predicted)]
                 [species (in-vector (dataset-table-column test "species"))])
         (if (equal? label species) 1.0 0.0))
       (length predicted)))]

@racket[xgb-classifier-predict-proba] has a list for each flower, with the probability of
each class in the order of @racket[xgb-classifier-result-classes].

@bold{Saving.} The model is a booster, and its file keeps the labels:

@chunk[<r34-save>
  (define file (make-temporary-file "iris-~a.ubj"))
  (save-model (xgb-classifier-result-booster fit) file)
  (define loaded (booster->xgb-classifier-result (load-model file)))
  (delete-file file)]

@chunk[<r34-run>
(define (run-example)
  <r34-data>
  <r34-train>
  <r34-predict>
  <r34-save>
  (hash 'classes (xgb-classifier-result-classes fit)
        'accuracy accuracy
        'predicted predicted
        'predicted-after-loading (xgb-classifier-predict loaded test)
        'first-probabilities (first (xgb-classifier-predict-proba fit test))))]

@chunk[<*>
  <r34-require>
  <r34-provide>
  <r34-run>]
