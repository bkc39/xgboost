#lang scribble/manual

@(require (for-label racket/base
                     racket/contract
                     (only-in polars dataframe?)
                     "../../main.rkt"))

@title[#:tag "getting-started"]{Getting Started}

This chapter trains a classifier on the classic
@hyperlink["https://archive.ics.uci.edu/ml/datasets/iris"]{iris} dataset,
mirroring XGBoost's
@hyperlink["https://xgboost.readthedocs.io/en/release_3.2.0/get_started.html"]{Python
Getting Started}. We read the data with @racketmodname[polars] and train
straight off the @tech{DataFrame}: @racket[dmatrix], @racket[train], and
@racket[predict] all accept a Polars @racket[dataframe?].

@racketblock[
(require xgboost
         (only-in polars read-csv ref len))

(code:comment "read data with polars")
(define features
  '("sepal_length" "sepal_width" "petal_length" "petal_width"))
(define df (read-csv "iris.csv"))

(code:comment "encode the string species column as integer classes 0/1/2")
(define species->class
  (hash "Iris-setosa" 0 "Iris-versicolor" 1 "Iris-virginica" 2))
(define labels
  (for/list ([i (in-range (len df))])
    (hash-ref species->class (ref (ref df "species") i))))

(code:comment "train directly on the DataFrame; #:labels gives the targets")
(define bst
  (train df
         #:columns features
         #:labels labels
         #:num-class 3
         #:objective "multi:softprob"
         #:max-depth 3
         #:eta 0.3
         #:rounds 20))

(code:comment "the model keeps the names of its features")
(define probs (predict bst df #:columns (booster-feature-names bst)))
]

The objective @racket["multi:softprob"] returns a list of three probabilities for each
row; the class is the @racket[argmax] of them.

Python's snippet uses the estimator @tt{XGBClassifier}. Its counterpart takes the species
as they are, chooses the objective, and predicts a species for each row:

@racketblock[
(define fit
  (xgb-classifier-fit df "species"
                      #:n-estimators 20
                      #:max-depth 3))
(xgb-classifier-predict fit df)
]

@racket[xgb-regressor-fit] is the same for numbers. @secref["reference-estimators"] has
both, and the @secref["ex-classifier"] and @secref["ex-regressor"] examples run them.

A complete, runnable, assertion-backed version --- including a reproducible
train/test split and a Parquet round-trip --- is the @secref["ex-iris-polars"]
example. For the demo-helper path that reads a bundled dataset and uses an explicit
DMatrix instead, see the @secref["ex-get-started"] example.
