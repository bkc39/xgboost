#lang scribble/manual

@(require (for-label datasets/core
                     racket/base
                     "../main.rkt"
                     "../plot.rkt"))

@title{XGBoost}

@author{bkc}

@racketmodname[xgboost] binds
@hyperlink["https://xgboost.readthedocs.io/"]{XGBoost} 3.5.0, the gradient-boosting
library. It trains regressors, classifiers, rankers and random forests on lists, vectors,
tables of @racketmodname[datasets/core] and Polars DataFrames, and predicts with them.
@racketmodname[xgboost/plot] draws trees, the importance of the features and the scores by
round.

The @secref["user-guide"] begins with @secref["getting-started"]. The @secref["examples"]
has complete programs, and @secref["changes-since-0.4"] says what to do before an update. The @secref["reference"] covers @racketmodname[xgboost] and its
lower layers, @racketmodfont{xgboost/foreign} and @racketmodfont{xgboost/foreign/raw}.

@bold{License.} This package is distributed under @bold{Apache-2.0}.

@bold{Acknowledgements.} The gradient-boosting library and its algorithms are
the work of the @hyperlink["https://github.com/dmlc/xgboost"]{XGBoost
contributors} at DMLC, whose tutorials this manual follows.

@bold{AI Disclosure.} This package and its documentation were created with the
use of AI tools.

@local-table-of-contents[]

@include-section["guide.scrbl"]
@include-section["cookbook.scrbl"]
@include-section["reference.scrbl"]
