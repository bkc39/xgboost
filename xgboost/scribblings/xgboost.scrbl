#lang scribble/manual

@(require (for-label ffi/vector
                     racket/base
                     "../main.rkt"))

@title{XGBoost}

@author{bkc}

@racketmodname[xgboost] binds
@hyperlink["https://xgboost.readthedocs.io/"]{XGBoost}, the gradient-boosting
library: build a DMatrix from lists, vectors, @racket[f32vector]s or polars
DataFrames, @racket[train] a booster, @racket[predict], and persist the model.

The manual has a task-oriented @secref["user-guide"], literate
@secref["examples"] that the test suite runs, and the @secref["reference"] for
@racketmodname[xgboost] and its lower layers, @racketmodfont{xgboost/foreign}
and @racketmodfont{xgboost/foreign/raw}.

@bold{License.} This package is distributed under @bold{Apache-2.0}.

@bold{Acknowledgements.} The gradient-boosting library and its algorithms are
the work of the @hyperlink["https://github.com/dmlc/xgboost"]{XGBoost
contributors} at DMLC, whose tutorials this manual follows.

@bold{AI Disclosure.} This package and its documentation were created with the
use of AI tools.

@local-table-of-contents[]

@include-section["xgboost-guide.scrbl"]
@include-section["examples.scrbl"]
@include-section["reference.scrbl"]
