#lang scribble/lp2

@(require (for-label datasets/core
                     (except-in racket/base filter)
                     racket/file
                     racket/list
                     (only-in polars dataframe filter len read-parquet ref series series->list
                              write-parquet)
                     xgboost))

@section[#:tag "ex-iris-polars"]{A model of a Parquet file}

@margin-note{Source: @filepath{xgboost/examples/30-iris-polars.rkt}}

Polars reads Parquet files as DataFrames, from which a fit takes its columns. This program
first writes such a file, of the irises that @secref["ex-classifier"] describes:

@chunk[<*>
(require datasets/core
         (prefix-in pl: (only-in polars filter))
         (only-in polars dataframe len read-parquet ref series series->list write-parquet)
         racket/file
         racket/list
         xgboost)

(provide accuracy flowers predicted)

(define iris (load-dataset-table 'iris))
(define file (make-temporary-file "iris-~a.parquet"))

(write-parquet
 (dataframe
  (map (lambda (name cells) (series (vector->list cells) #:name name))
       (dataset-table-names iris)
       (vector->list (dataset-table-columns iris))))
 file)]

A series of booleans selects the rows of a DataFrame. Every fourth flower is kept for the
test:

@chunk[<*>
(define flowers (read-parquet file))
(delete-file file)

(define test?
  (map (lambda (row) (zero? (modulo row 4))) (range (len flowers))))
(define test (pl:filter flowers (series test?)))
(define training (pl:filter flowers (series (map not test?))))]

The model finds its features in a DataFrame by name, so the one to predict from can keep the
column @tt{species}. At least 9 of 10 predictions are right:

@chunk[<*>
(define fit
  (xgb-classifier-fit training "species"
                      #:n-estimators 50
                      #:learning-rate 0.1
                      #:max-depth 3))
(define predicted (xgb-classifier-predict fit test))

(define accuracy
  (/ (count equal? (series->list (ref test "species")) predicted)
     (len test)))

(printf "accuracy: ~a\n" (exact->inexact accuracy))]
