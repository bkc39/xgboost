#lang scribble/manual

@(require (for-label datasets/core
                     "../main.rkt"))

@title[#:tag "user-guide" #:style 'toc]{User Guide}

The chapters follow a model from its data to its use. Most of their data is from
@racketmodname[datasets/core], which is installed with @racketmodname[xgboost]. The @secref["reference"] has the contract of every function.

@local-table-of-contents[]

@include-section["guide/getting-started.scrbl"]
@include-section["guide/choosing.scrbl"]
@include-section["guide/data.scrbl"]
@include-section["guide/training.scrbl"]
@include-section["guide/prediction.scrbl"]
@include-section["guide/ranking.scrbl"]
@include-section["guide/recipes.scrbl"]
@include-section["guide/models.scrbl"]
@include-section["guide/config.scrbl"]
@include-section["guide/changes.scrbl"]
