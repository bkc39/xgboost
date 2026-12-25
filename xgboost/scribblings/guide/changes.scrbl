#lang scribble/manual

@(require (for-label (only-in ffi/vector f32vector)
                     (only-in racket/flonum flvector)
                     racket/base
                     "../../main.rkt"
                     (only-in "../../foreign.rkt" dmatrix-set-float-info!)))

@title[#:tag "changes-since-0.3"]{Changes since 0.3}

A program for version 0.3 needs the new names, and maybe one of the other edits.

@section[#:tag "new-names"]{New names}

The old names are gone:

@tabular[#:style 'boxed #:column-properties '(left left) #:row-properties '(bottom-border ())
 (list
  (list @bold{0.3} @bold{Now})
  (list @racketidfont{make-dmatrix} @racket[dmatrix])
  (list @racketidfont{make-dmatrix-from-csr} @racket[csr->dmatrix])
  (list @racketidfont{make-dmatrix-from-csc} @racket[csc->dmatrix])
  (list @racketidfont{make-dmatrix-from-columnar} @racket[columns->dmatrix])
  (list @racketidfont{make-dmatrix-from-uri} @racket[uri->dmatrix])
  (list @racketidfont{dataframe->dmatrix} @racket[dmatrix])
  (list @racketidfont{make-booster} @racket[booster])
  (list @racketidfont{predict-from-dense} @racket[inplace-predict])
  (list @racketidfont{predict-from-csr} @racket[inplace-predict-csr])
  (list @racketidfont{predict-from-columnar} @racket[inplace-predict-columns])
  (list @racketidfont{save-model-to-bytes} @racket[booster->model-bytes])
  (list @racketidfont{load-model-from-bytes} @racket[model-bytes->booster])
  (list @racketidfont{eval-one-iter} @racket[booster-eval-one-iter])
  (list @racketidfont{xgboost-get-global-config} @racket[xgboost-global-config]))]

@section[#:tag "changed-arguments"]{Arguments}

@itemlist[
 @item{@racket[#:nrow] is gone. A flat @racket[f32vector] or @racket[flvector] needs only
       @racket[#:ncol].}
 @item{A flat list or vector is no longer a matrix. Give a list or vector of rows.}
 @item{The missing value of @racket[csr->dmatrix], @racket[csc->dmatrix] and
       @racket[columns->dmatrix] is @racket[#:missing], not the last argument.}
 @item{The @racket[#:feature-columns] of a DataFrame are @racket[#:columns].}
 @item{@racket[#:iteration-end n] is @racket[#:iteration-range (cons 0 n)].}
 @item{@racket[train] refuses @racket[#:labels] with a DMatrix, which it ignored.}]

@section[#:tag "changed-results"]{Results}

@itemlist[
 @item{@racket[predict] gives one entry for each row. Where a row has several numbers, as
       with @racket["multi:softprob"], @racket['contribs] or @racket['leaf], the entry is a
       list; the result was one flat list. @racket[#:as 'f32vector] is flat as before.}
 @item{@racket[train] with @racket[#:evals] prints the scores of every round.
       @racket[#:verbose-eval #f] turns that off.}
 @item{A model keeps the names of its features. They replace @tt{f0}, @tt{f1} and so on in
       @racket[booster-dump] and @racket[booster-feature-score].}
 @item{An @racket[#:objective-fn] gets the scores that XGBoost trains with. For the booster
       @racket["dart"] they leave out the dropped trees.}
 @item{A base margin counts in a prediction, also if it was set after a training with, or a
       prediction for, the same DMatrix.}
 @item{A null in a column of Polars is a missing value, and NaN from
       @racket[series->f32vector]. It was an error.}
 @item{@racket[save-model], @racket[load-model], @racket[uri->dmatrix] and
       @racket[dmatrix-save-binary!] complete a relative path with
       @racket[current-directory]. They used the directory in which the process started.}]

@section[#:tag "new-errors"]{Errors}

These calls gave a result, and now raise an exception:

@itemlist[
 @item{data whose names are not the model's, or in another order, in training, evaluation and
       prediction. @racket[#:validate-features? #f] turns this off for a prediction.}
 @item{a feature name with @litchar{[}, @litchar{]} or @litchar{<}, also of a column, and a
       name that two features have;}
 @item{two evaluation sets with one name;}
 @item{an evaluation set without labels, or without bounds for a survival metric;}
 @item{a number of labels other than that of the rows, as for several targets. Set those with
       @racket[(dmatrix-set-float-info! dm "label" (f32vector 1.0 2.0 3.0 4.0))] from
       @racketmodname[xgboost/foreign #:indirect], row by row;}
 @item{@racket['()] to remove the labels, weights or groups of a DMatrix;}
 @item{a column of the labels that is also in @racket[#:columns];}
 @item{@racket[#:ncol] with rows;}
 @item{a URI, such as @tt{file:///tmp/model.ubj}, for @racket[save-model];}
 @item{group sizes that do not sum to the number of rows, in @racket[dmatrix-set-group!];}
 @item{a code of a feature of type @racket["c"] that is not an integer;}
 @item{an infinite number in the data of an in-place prediction;}
 @item{a part of the rounds of a @racket["gblinear"] model, which used all;}
 @item{a weight for each query with the booster @racket["gblinear"];}
 @item{@racket[dmatrix-slice] of a DMatrix whose weights fit neither its rows nor its
       queries.}]

A query without rows, with the objective @racket["rank:map"], could end the process, and is
an error now. An error of XGBoost in a training begins with @tt{train:}, and no longer with
@tt{booster-update-one-iter!:}.

@section[#:tag "changed-foreign"]{The foreign interface}

In @racketmodname[xgboost/foreign #:indirect], the prediction functions return two values,
the numbers and their dimensions. They take @racket[#:iteration-range] instead of
@racket[#:iteration-end], and have no @racket[#:config] or @racket[#:proxy]. The unsafe
@racketidfont{dmatrix-create-from-csr-array-interface} and
@racketidfont{dmatrix-create-from-csc-array-interface} are gone. The procedures of
@tt{xgboost/foreign/raw} for training and prediction have other arguments.

@section[#:tag "changed-packages"]{Packages}

@tt{datasets-core} is a new dependency. The native packages are version 0.4. A library of
your own, for @envvar{XGBOOST_NATIVE_LIB_PATH}, must be built again from the sources of this
version.
