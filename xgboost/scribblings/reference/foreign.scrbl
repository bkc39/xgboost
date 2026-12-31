#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-foreign"]{Lower Layers}

The @racketmodfont{xgboost/foreign} module additionally exposes lower-level
DMatrix constructors for URI loading and for dense, CSR, CSC, and columnar
input from @racketmodname[ffi/vector] buffers, intended for callers that
already work with native-style buffers. Entry points that take raw XGBoost JSON
array-interface strings read whatever address the string names, so they live
in the @racketidfont{unsafe} submodule of @racketmodfont{xgboost/foreign}, as
nothing can check that the memory is there.
@racketmodfont{xgboost/foreign} also exposes
local DMatrix metadata and dataset operations such as feature names/types, uint
info, row slicing, binary DMatrix saving, and quantile-cut inspection. Booster
inspection APIs cover lifecycle queries, JSON config round-trips, attributes,
feature info, model dumps, and feature scores. CPU inplace prediction APIs
support dense, CSR, and columnar inputs, with a base margin, for serving-style
prediction without constructing a DMatrix first. Every prediction function
there returns two values, the predictions row by row and the list of their
dimensions, and takes the rounds to use as a pair, @racket[#:iteration-range]:
the first round and the one after the last, @racket[0] for the end of the model.
A range without rounds is an error, except @racket['(0 . 0)], all of them; only
values and margins may begin at a later round. A parameter that needs another, as the
objective @racket["multi:softprob"] needs @tt{num_class}, is set together with it, by
@racketidfont{booster-set-params!}.
Custom objective training is available by supplying gradient and Hessian
vectors, with one number for each row and output, for one boosting iteration at
a time.

These mistakes, which the functions of @racketmodname[xgboost] refuse, are not refused
there, as in Python:

@itemlist[
 @item{A training with the objective @racket["rank:map"] and a query without rows ends
  the process.}
 @item{Queries and weights are not checked: a weight for each query with
  @racket["multi:softprob"] ends the process, and so do queries that changed after a ranking
  metric used the DMatrix.}
 @item{A @racket["gblinear"] booster reads past the end of weights that are one for each
  query, so the model is wrong and differs from run to run.}
 @item{A prediction for a @racket[quantile-dmatrix] is wrong if a split of the model is inside
  one of its bins.}
 @item{An evaluation set with fewer features than the model is scored as if they were
  missing.}
 @item{The metrics @tt{ams@"@"} and @racket["cox-nloglik"] read past the end of the labels
  of a set with several for each row, and give a wrong score. The second is the default
  metric of @racket["survival:cox"].}
 @item{The metric @racket["mphe"] ends the process for a set with more labels for each row
  than the model has outputs.}
 @item{These three metrics give a wrong score for a set with one label for each row and a
  model with several outputs.}]
