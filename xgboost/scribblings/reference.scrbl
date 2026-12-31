#lang scribble/manual

@(require "reference/common.rkt")

@title[#:tag '("reference" "Example") #:style 'toc]{API Reference}

@defmodule[xgboost]

This is the complete contract reference for the high-level
@racketmodname[xgboost] API. For a task-oriented walkthrough, start with the
@secref["getting-started"] chapter of the @secref["user-guide"] above.

@racketblock[
(require datasets/core xgboost)

(define dtrain
  (dmatrix (load-dataset-table 'mtcars)
           #:labels "mpg"
           #:columns '("wt" "hp" "qsec")))

(define model
  (train dtrain
         #:objective "reg:squarederror"
         #:max-depth 2
         #:eta 0.2
         #:verbosity 0
         #:rounds 10))

(predict model dtrain)
]

@local-table-of-contents[]

@include-section["reference/data.scrbl"]
@include-section["reference/dmatrix.scrbl"]
@include-section["reference/estimators.scrbl"]
@include-section["reference/training.scrbl"]
@include-section["reference/cross-validation.scrbl"]
@include-section["reference/callbacks.scrbl"]
@include-section["reference/prediction.scrbl"]
@include-section["reference/boosters.scrbl"]
@include-section["reference/plots.scrbl"]
@include-section["reference/saving.scrbl"]
@include-section["reference/process.scrbl"]
@include-section["reference/foreign.scrbl"]
