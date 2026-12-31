#lang scribble/manual

@(require scribble/example
          "utils.rkt"
          (for-label (only-in datasets/core dataset-missing dataset-table dataset-table-column dataset-table?
                              load-dataset-table)
                     ffi/vector
                     racket/base
                     racket/contract
                     racket/dict
                     (only-in racket/list flatten make-list)
                     (only-in racket/flonum flvector flvector?)
                     (only-in pict pict?)
                     (only-in plot
                              no-ticks
                              plot-height
                              plot-pict
                              plot-title
                              plot-width
                              plot-y-ticks
                              plot-y-transform
                              vrule)
                     (only-in plot/utils renderer2d?)
                     (only-in polars dataframe? series?)
                     "../main.rkt"
                     "../plot.rkt"))

@(define ev (make-xgboost-eval))
@(ev '(require xgboost))

@title[#:tag "reference"]{API Reference}

@defmodule[xgboost]

This is the complete contract reference for the high-level
@racketmodname[xgboost] API. For a task-oriented walkthrough, start with the
@secref["getting-started"] chapter of the @secref["user-guide"] above.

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

@section{Example}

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

@section{Data}

@defproc[(dmatrix? [v any/c]) boolean?]{
Returns @racket[#t] when @racket[v] is a high-level DMatrix value produced by
@racket[dmatrix].
}

@subsection[#:tag "reference-input"]{Input}

@racket[dmatrix], @racket[train], @racket[predict] and @racket[inplace-predict]
read the same data. The contracts of this chapter use these names, which
@racketmodname[xgboost] does not export:

@itemlist[
 @item{@racketidfont{data/c}: a non-empty list or vector of rows, which are lists,
  vectors, @racket[f32vector]s or @racket[flvector]s of one length; a
  @racketmodname[datasets/core] table; a Polars DataFrame; or a row-major
  @racket[f32vector] or @racket[flvector], which needs @racket[#:ncol].}
 @item{@racketidfont{numbers/c}: a list, vector, @racket[f32vector],
  @racket[flvector] or Polars series.}
 @item{@racketidfont{row-values/c}: @racket[#f]; a @racketidfont{numbers/c} with one
  entry per row; or, for a table or DataFrame, the name of a column, as a string or
  symbol.}
 @item{@racketidfont{labels/c}: a @racketidfont{row-values/c}; or, for several labels
  per row, a list or vector of rows of numbers of one length, a table or DataFrame of
  labels, or, if the data is a table or DataFrame, a list of its column names.}
 @item{@racketidfont{base-margin/c}: a @racketidfont{row-values/c}; or, with a number
  for each output of a model, a list or vector of rows of numbers, or a
  @racketidfont{numbers/c} of all of them, row by row.}
 @item{@racketidfont{categorical/c}: @racket[#f]; or, for a table or DataFrame,
  @racket[#t] or a list whose elements are names of columns, or pairs of such a name
  and the list of its categories: see @secref["reference-categories"].}
 @item{@racketidfont{model/c}: a trained booster, or the result of
  @racket[xgb-regressor-fit], @racket[xgb-classifier-fit], @racket[xgb-ranker-fit] or
  a random forest's fit.}
 @item{@racketidfont{param-value/c}: the value of a parameter of XGBoost: a string,
  symbol, keyword, boolean, real number except NaN, or list of two or more real numbers.
  A number must have a finite float. Only @tt{gamma}, @tt{lambda}, @tt{alpha} and
  @tt{min_child_weight}, by any of their names, can be @racket[+inf.0]. The same holds for
  numbers in a string, such as @racket["nan"] or @racket["inf"].}]

Numbers become the nearest 32-bit floats. NaN, @racket[dataset-missing], a Polars
null and the value of @racket[#:missing] are missing. A number that is infinite as
a 32-bit float is an error, unless @racket[#:missing] is infinite. So is a cell
that is not a number, @racket[#t] and @racket[#f] among them; a Polars boolean
column is 1 and 0. A string column is an error unless @racket[#:categorical] asks for
it, or @racket[#:columns] leaves it out.

@subsection[#:tag "reference-feature-names"]{Feature Names}

A table or DataFrame gives a DMatrix the names of its columns, and the types
@racket["int"], @racket["i"] (for booleans) or @racket["float"]; a table's column
is @racket["int"] if all its numbers are integers. A name with @litchar{[},
@litchar{]}, @litchar{<} or a NUL is an error, unless @racket[#:feature-names]
gives others.

A booster takes the names and types of the first DMatrix with names that it is
trained or evaluated on, and keeps them when it is saved. From then on, as in Python:

@itemlist[
 @item{a DMatrix for training, evaluation or prediction must have the same names in
  the same order; one without names is an error;}
 @item{other data given to @racket[predict] or @racket[inplace-predict] must have
  the same names in the same order, or no names;}
 @item{such data must have the model's number of features; a DMatrix may have
  fewer, except for contributions and interactions;}
 @item{an evaluation set must also have that number, unless it was read from a file,
  where a DMatrix has only the features up to the last one in the file.}]

Nothing is reordered: @racket[(predict model df #:columns (booster-feature-names model))]
selects and orders the columns. @racket[#:validate-features? #f] skips the check of
the names, not that of their number.

@subsection[#:tag "reference-categories"]{Categories}

Text is an error unless @racket[#:categorical] asks for it: @racket[#t] for all text
columns, or a list of columns. A column of integers can be in the list too. An element
of the list is a name, or a name with its categories, in the order of their codes:

@racketblock[
(define titanic (load-dataset-table 'titanic))
(dmatrix titanic #:columns '("class" "sex") #:categorical #t)
(dmatrix titanic #:columns '("class") #:categorical '(("class" "Crew" "3rd" "2nd" "1st")))
(dmatrix (load-dataset-table 'mtcars)
         #:labels "mpg" #:columns '("wt" "cyl") #:categorical '("cyl"))]

Without the categories, text is in the order of @racket[string<?] and integers are in
that of @racket[<], as in pandas. The empty string is a category.
@racket[dataset-missing] and a Polars null are missing values; @racket[#:missing] is for
the columns of numbers only. The text columns of a DataFrame are those of type String,
Categorical and Enum. An Enum has the order of its declaration, with the categories that
no row has.

The model keeps the categories, also when it is saved, copied or sliced;
@racket[booster-categories] returns them. A table given to @racket[predict],
@racket[inplace-predict] or @racket[#:evals], or to @racket[train] with @racket[#:from],
is then read by them, so the order and number of its values do not matter. A value that
is not one of the categories is an error, or, with
@racket[#:unseen-category 'missing], a missing value.

Any other data has codes for its categories: integers from @racket[0] to
@racket[16777215], in the features of type @racket["c"].

@racketblock[
(define cars (load-dataset-table 'mtcars))
(define rows
  (for/list ([weight (dataset-table-column cars "wt")]
             [manual (dataset-table-column cars "am")])
    (list weight manual)))
(dmatrix rows #:feature-types '("float" "c"))]

A model trained on codes takes codes, also from an integer column of a table; it does
not know which text they are. A model that has categories takes text, integers or a
DMatrix with the same categories, and codes only with
@racket[#:validate-features? #f].

To predict or evaluate, a model takes the numbers of a DMatrix for the codes of a feature
that is not of type @racket["c"] there, as Python does, and does not check that they are
codes. To train on, such a DMatrix is an error. An evaluation set does not make a feature
categorical: that is an error if the training data has numbers.

The categories are the model's attribute @racket["xgboost-rkt:categories"]. Python does
not read it, so give the model codes there. Nor does Python change it: after
@racketidfont{set_attr(**other.attributes())}, or more training there on other categories,
it does not belong to the model's codes, and tables are read by the wrong ones. Remove it
then; the model takes codes from there on:

@racketblock[
(booster-delete-attr! model "xgboost-rkt:categories")]

A model that Python trained on the categories of pandas has them, but not in that
attribute. It takes codes here too, and training cannot go on from it.

The training methods @racket["exact"] and
@racket["gblinear"] do not take categorical features.

@deftogether[(@defproc[(dmatrix-categories [dm dmatrix?])
                       (listof (cons/c string? (listof (or/c string? exact-integer?))))]
              @defproc[(booster-categories [booster booster?])
                       (listof (cons/c string? (listof (or/c string? exact-integer?))))])]{
Return the name and the categories of each categorical feature of a DMatrix, or of the
data that a model was trained on, as @racket[#:categorical] takes them. The features
that were given as codes are not in the list.

@racketblock[
(dmatrix test-cars #:categorical (booster-categories model))]

A feature without a name is @racket["f0"], @racket["f1"] and so on, by its position.
@racket[#:categorical] names columns of the table: if the data was given other names by
@racket[#:feature-names], or none, replace those in the list by the columns'. A
DMatrix written by @racket[dmatrix-save-binary!] keeps the types, but not the
categories.
}

@subsection{Constructors}

@defproc[(dmatrix [X data/c]
                  [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                  [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                  [#:missing missing real? +nan.0]
                  [#:categorical categorical categorical/c #f]
                  [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                  [#:labels labels labels/c #f]
                  [#:weights weights row-values/c #f]
                  [#:base-margin base-margin base-margin/c #f]
                  [#:group group (or/c #f numbers/c) #f]
                  [#:qid qid row-values/c #f]
                  [#:label-lower-bound lower row-values/c #f]
                  [#:label-upper-bound upper row-values/c #f]
                  [#:feature-names names (or/c #f (listof string?)) #f]
                  [#:feature-types types (or/c #f (listof string?)) #f]
                  [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         dmatrix?]{
Creates a DMatrix from @racket[X], read as @secref["reference-input"] says.

Per-row arguments are sequences or, for a table or DataFrame, column names.
@racket[columns] selects and orders the features. Columns named by @racket[labels] or
another argument are not features.
@racket[categorical] says which of them are categorical, instead of
@racket[types]; see @secref["reference-categories"].

Ranking data has @racket[group], the number of rows of each query, or
@racket[qid], a non-decreasing query id per row, and then one weight per query. The
objective @racket["rank:map"] cannot train with a query that has no rows, nor the booster
@tt{gblinear} with a weight for each query. The metrics @racket["ndcg"], @racket["map"] and
@racket["pre"] do not take a weight per row.
@racket[base-margin] is the raw score to start from, such as the @racket['margin]
prediction of another model.
@racket[upper] is @racket[+inf.0] for a right-censored row.

@racketblock[
(define air (load-dataset-table 'airquality))
(dmatrix air #:labels "temp" #:columns '("wind" "solar-r"))
(dmatrix air #:labels "temp" #:qid "month")
(define wind (vector->list (dataset-table-column air "wind")))
(dmatrix (map list wind) #:feature-names '("wind"))
(dmatrix (list->f32vector (map real->double-flonum wind)) #:ncol 1)]

A row may have several labels, each of which a model predicts:

@examples[#:eval ev #:label #f
(define two (dmatrix '((1 2) (3 4)) #:labels '((0 1) (1 0))))
(dmatrix-label two)
]

Racket's garbage collector frees a DMatrix that is unreachable; to free one
earlier, require @racket[(submod xgboost/foreign unsafe)].

Do not change a DMatrix while another thread reads it: reading a field takes a
native call and then a copy, and a change between the two can free the memory
being copied.
}

@defproc[(csr->dmatrix [indptr u64vector?]
                       [indices u32vector?]
                       [values f32vector?]
                       [ncol exact-positive-integer?]
                       [#:missing missing real? +nan.0]
                       [#:labels labels labels/c #f]
                       [#:weights weights row-values/c #f]
                       [#:base-margin base-margin base-margin/c #f]
                       [#:group group (or/c #f numbers/c) #f]
                       [#:qid qid row-values/c #f]
                       [#:label-lower-bound lower row-values/c #f]
                       [#:label-upper-bound upper row-values/c #f]
                       [#:feature-names names (or/c #f (listof string?)) #f]
                       [#:feature-types types (or/c #f (listof string?)) #f]
                       [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         dmatrix?]{
Creates a DMatrix from compressed sparse rows: row @racket[_i] has the entries
from @racket[indptr][@racket[_i]] to @racket[indptr][@racket[_i]+1]. Absent
entries are missing. The other keywords are those of @racket[dmatrix], from
@racket[#:labels] on, without column names.

Here are the ozone and the wind of two days of @racket['airquality], labelled with the
temperature. The ozone of the second day is missing:

@racketblock[
(csr->dmatrix (u64vector 0 2 3) (u32vector 0 1 1) (f32vector 18.0 11.5 14.3) 2
              #:labels '(62 56))]

@racket[indptr] must start at @racket[0], never decrease and end at the length
of @racket[values], which is also that of @racket[indices], and each index must be
below @racket[ncol]; otherwise @racket[exn:fail:contract] is raised. A row may be
empty, and @racket[(u64vector 0)] describes a matrix without rows.
}

@defproc[(csc->dmatrix [indptr u64vector?]
                       [indices u32vector?]
                       [values f32vector?]
                       [nrow exact-nonnegative-integer?]
                       [#:missing missing real? +nan.0]
                       [#:labels labels labels/c #f]
                       [#:weights weights row-values/c #f]
                       [#:base-margin base-margin base-margin/c #f]
                       [#:group group (or/c #f numbers/c) #f]
                       [#:qid qid row-values/c #f]
                       [#:label-lower-bound lower row-values/c #f]
                       [#:label-upper-bound upper row-values/c #f]
                       [#:feature-names names (or/c #f (listof string?)) #f]
                       [#:feature-types types (or/c #f (listof string?)) #f]
                       [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         dmatrix?]{
Creates a DMatrix from compressed sparse columns: as @racket[csr->dmatrix], with
the row of each entry in @racket[indices], below @racket[nrow].
}

@defproc[(columns->dmatrix [columns (non-empty-listof f32vector?)]
                           [#:missing missing real? +nan.0]
                           [#:labels labels labels/c #f]
                           [#:weights weights row-values/c #f]
                           [#:base-margin base-margin base-margin/c #f]
                           [#:group group (or/c #f numbers/c) #f]
                           [#:qid qid row-values/c #f]
                           [#:label-lower-bound lower row-values/c #f]
                           [#:label-upper-bound upper row-values/c #f]
                           [#:feature-names names (or/c #f (listof string?)) #f]
                           [#:feature-types types (or/c #f (listof string?)) #f]
                           [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         dmatrix?]{
Creates a DMatrix from one @racket[f32vector] per column, all of one length, with
the keywords of @racket[csr->dmatrix].
}

@defproc[(uri->dmatrix [uri-or-path (or/c path-string? string?)]
                       [#:format format (or/c #f "libsvm" "csv") #f]
                       [#:silent? silent? any/c #t])
         dmatrix?]{
Loads a DMatrix from a file, or from a URI such as @racket["s3://bucket/days.csv"] if the
XGBoost library was built for that. A relative path is completed with
@racket[current-directory]. In a string that does not name a file, @litchar{;} separates
several files, and @litchar{?} or @litchar{#} ends them. XGBoost reads no file with a
@litchar{#} in its path, and no text file with a @litchar{?} or @litchar{;}. When
@racket[#:format] is a string, it is appended as a query parameter (for example, libsvm-format
files load as @racket[#:format "libsvm"]). XGBoost deprecates text files, and warns when it
reads one; @racket[csr->dmatrix] and @racket[dmatrix] take the same data.
}

@defproc[(quantile-dmatrix [X data/c]
                           [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                           [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                           [#:missing missing real? +nan.0]
                           [#:categorical categorical categorical/c #f]
                           [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                           [#:max-bin max-bin (or/c #f (integer-in 2 2147483647)) #f]
                           [#:ref ref (or/c #f quantile-dmatrix?) #f]
                           [#:nthread nthread (or/c #f exact-positive-integer?) #f]
                           [#:labels labels labels/c #f]
                           [#:weights weights row-values/c #f]
                           [#:base-margin base-margin base-margin/c #f]
                           [#:group group (or/c #f numbers/c) #f]
                           [#:qid qid row-values/c #f]
                           [#:label-lower-bound lower row-values/c #f]
                           [#:label-upper-bound upper row-values/c #f]
                           [#:feature-names names (or/c #f (listof string?)) #f]
                           [#:feature-types types (or/c #f (listof string?)) #f]
                           [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         quantile-dmatrix?]{
Creates a DMatrix that keeps the bin of each value, not the value. Training with the tree
method @racket["hist"], the default, then needs much less memory. On the CPU it gives the
same model as a @racket[dmatrix]. The keywords are those of @racket[dmatrix], and three more.

A feature of numbers has up to @racket[max-bin] bins, by default as many as in @racket[ref],
or else 256. Training needs the same number as its parameter @tt{max_bin}. A feature of
categories has a bin for each category. @racket[nthread] is the number of threads that find the
bins, by default all.

Make evaluation data with the training matrix as @racket[ref]. That gives it the same bins,
the feature names and types, and the categories: @racket[#:categorical] is an error together
with @racket[ref]. A category that no row of @racket[ref] has is an error.

The last bin of a feature ends at about twice the largest value in @racket[ref], or at 0.00001
if that value is 0 or less. A larger value counts as one inside the last bin, so its row may
score otherwise than in a @racket[dmatrix]. Rows of @racket[ref] with the weight 0 do not count
for the largest value.

@examples[#:eval ev #:label #f
(define dtrain
  (quantile-dmatrix '((1.0 5.0) (2.0 3.0) (3.0 4.0) (4.0 1.0))
                    #:labels '(1 2 3 5)
                    #:max-bin 4))
(define dvalid (quantile-dmatrix '((1.5 4.0) (3.5 2.0)) #:labels '(1 4) #:ref dtrain))
(define model
  (train dtrain #:params '((max_bin . 4)) #:rounds 2 #:evals (list (cons "valid" dvalid))))
(dmatrix->list dvalid)
]

@racket[dmatrix->list] gives the lower edge of each bin. The first bin has none, and gives
the largest number below its upper edge.

Weights shape the bins, so give them here: @racket[dmatrix-set-weight!] does not change the
bins.

A model can use this DMatrix to predict, evaluate or continue its training if each of its
splits is between two bins. So it is for a model trained on the same bins, or with @racket["hist"]
and the same @tt{max_bin} on a @racket[dmatrix] of the same rows and weights, also after it was
saved and loaded. An older XGBoost had other bins for the same rows, so its models, as those of
version 0.4 of this package, usually need a @racket[dmatrix]. A split inside a bin is an error,
even if no value of the data is near it: use a @racket[dmatrix], or make the bins with
@racket[#:ref].

If @racket[train] gets a quantile DMatrix to train on, it refuses an evaluation set without an edge
that is between two bins of the training data, before the first round. If it gets a
@racket[dmatrix], the error may come in a later round, and the rounds before it are lost.

The first use of a model with other bins than those it was trained on looks through its trees.
In @racket[train], this happens in each round for an evaluation set with other bins than the
training data, and for each one if the training data is a @racket[dmatrix].

A quantile DMatrix cannot be sliced, saved or given to @racket[cv]. It does not train with
the tree methods @racket["exact"] and @racket["approx"], the booster @tt{gblinear} or another
@tt{sparse_threshold}.
}

@defproc[(csr->quantile-dmatrix [indptr u64vector?]
                                [indices u32vector?]
                                [values f32vector?]
                                [ncol exact-positive-integer?]
                                [#:missing missing real? +nan.0]
                                [#:max-bin max-bin (or/c #f (integer-in 2 2147483647)) #f]
                                [#:ref ref (or/c #f quantile-dmatrix?) #f]
                                [#:nthread nthread (or/c #f exact-positive-integer?) #f]
                                [#:labels labels labels/c #f]
                                [#:weights weights row-values/c #f]
                                [#:base-margin base-margin base-margin/c #f]
                                [#:group group (or/c #f numbers/c) #f]
                                [#:qid qid row-values/c #f]
                                [#:label-lower-bound lower row-values/c #f]
                                [#:label-upper-bound upper row-values/c #f]
                                [#:feature-names names (or/c #f (listof string?)) #f]
                                [#:feature-types types (or/c #f (listof string?)) #f]
                                [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         quantile-dmatrix?]{
As @racket[csr->dmatrix], with the keywords @racket[#:max-bin], @racket[#:ref] and
@racket[#:nthread] of @racket[quantile-dmatrix]. A row cannot have two entries for one column.
If the columns of a row are out of order, a copy of the entries is sorted first.
}

@defproc[(csc->quantile-dmatrix [indptr u64vector?]
                                [indices u32vector?]
                                [values f32vector?]
                                [nrow exact-nonnegative-integer?]
                                [#:missing missing real? +nan.0]
                                [#:max-bin max-bin (or/c #f (integer-in 2 2147483647)) #f]
                                [#:ref ref (or/c #f quantile-dmatrix?) #f]
                                [#:nthread nthread (or/c #f exact-positive-integer?) #f]
                                [#:labels labels labels/c #f]
                                [#:weights weights row-values/c #f]
                                [#:base-margin base-margin base-margin/c #f]
                                [#:group group (or/c #f numbers/c) #f]
                                [#:qid qid row-values/c #f]
                                [#:label-lower-bound lower row-values/c #f]
                                [#:label-upper-bound upper row-values/c #f]
                                [#:feature-names names (or/c #f (listof string?)) #f]
                                [#:feature-types types (or/c #f (listof string?)) #f]
                                [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         quantile-dmatrix?]{
As @racket[csr->quantile-dmatrix], from compressed sparse columns. They are converted to rows
first, which takes memory for a second copy of the entries.
}

@defproc[(columns->quantile-dmatrix [columns (non-empty-listof f32vector?)]
                                    [#:missing missing real? +nan.0]
                                    [#:max-bin max-bin (or/c #f (integer-in 2 2147483647)) #f]
                                    [#:ref ref (or/c #f quantile-dmatrix?) #f]
                                    [#:nthread nthread (or/c #f exact-positive-integer?) #f]
                                    [#:labels labels labels/c #f]
                                    [#:weights weights row-values/c #f]
                                    [#:base-margin base-margin base-margin/c #f]
                                    [#:group group (or/c #f numbers/c) #f]
                                    [#:qid qid row-values/c #f]
                                    [#:label-lower-bound lower row-values/c #f]
                                    [#:label-upper-bound upper row-values/c #f]
                                    [#:feature-names names (or/c #f (listof string?)) #f]
                                    [#:feature-types types (or/c #f (listof string?)) #f]
                                    [#:feature-weights feature-weights (or/c #f numbers/c) #f])
         quantile-dmatrix?]{
As @racket[csr->quantile-dmatrix], from one @racket[f32vector] per column, which is not
copied.
}

@deftogether[(@defproc[(quantile-dmatrix? [v any/c]) boolean?]
              @defproc[(quantile-dmatrix-max-bin [dm quantile-dmatrix?])
                       (integer-in 2 2147483647)])]{
Whether @racket[v] is a DMatrix of bins, and the largest number of bins that a feature of
numbers can have.
}

@subsection[#:tag "reference-polars"]{Polars Conversions}

@defproc[(series->f32vector [s series?]) f32vector?]{
Reads a numeric Polars series. A null becomes @racket[+nan.0].
}

@defproc[(dataframe-column->f32vector [df dataframe?]
                                      [column (or/c string? exact-nonnegative-integer?)])
         f32vector?]{
Reads one column of @racket[df], by name or position, as
@racket[series->f32vector].
}

@subsection{Contents}

@defproc[(dmatrix-rows [dm dmatrix?]) exact-nonnegative-integer?]{
Returns the row count of @racket[dm].
}

@defproc[(dmatrix-cols [dm dmatrix?]) exact-nonnegative-integer?]{
Returns the column count of @racket[dm].
}

@defproc[(dmatrix->list [dm dmatrix?]) (listof (listof real?))]{
Materializes @racket[dm] as a list of row lists. Missing entries appear as
@racket[+nan.0].
}

@defproc[(dmatrix-show [dm dmatrix?] [port output-port? (current-output-port)])
         void?]{
Writes a human-readable rendering of @racket[dm] to @racket[port].
}

@defproc[(dmatrix-slice [dm dmatrix?]
                        [indices (or/c list? vector? s32vector?)]
                        [#:allow-groups? allow-groups? any/c #f])
         dmatrix?]{
Returns a fresh DMatrix containing the rows of @racket[dm] selected by
@racket[indices]. Pass @racket[#:allow-groups? #t] to slice a DMatrix that
carries ranking group information; the result has neither the groups nor the
weights of the queries, so set them again. An index outside @racket[dm]'s rows raises
@racket[exn:fail:contract], and so do weights that are neither one for each row nor one
for each query, and bounds that are not one for each row. A @racket[quantile-dmatrix] cannot
be sliced.
}

@defproc[(dmatrix-save-binary! [dm dmatrix?]
                               [path path-string?]
                               [#:silent? silent? any/c #t])
         void?]{
Writes @racket[dm] to @racket[path], or to a URI, in XGBoost's binary buffer format.
Reload with @racket[uri->dmatrix]. A @racket[quantile-dmatrix] cannot be saved.
}

@section{DMatrix Metadata}

The setters do what the keywords of @racket[dmatrix] do, for a DMatrix that
exists. They take values, not a column name.

@deftogether[(@defproc[(dmatrix-set-label! [dm dmatrix?] [xs labels/c]) void?]
              @defproc[(dmatrix-set-weight! [dm dmatrix?] [xs numbers/c]) void?]
              @defproc[(dmatrix-set-base-margin! [dm dmatrix?] [xs numbers/c]) void?]
              @defproc[(dmatrix-set-label-lower-bound! [dm dmatrix?] [xs numbers/c]) void?]
              @defproc[(dmatrix-set-label-upper-bound! [dm dmatrix?] [xs numbers/c]) void?])]{
Set one value per row, except that the weights of ranking data are one per
query, and that labels and margins may have several per row, in rows; a margin also row
by row. New labels may be more or fewer per row than the old.
Labels, weights and margins must be finite, weights not negative, and bounds not NaN.

A booster that has used @racket[dm] follows a change of the margin, in every
thread but one that moves to another OS thread meanwhile, as XGBoost keeps what it
predicts for each OS thread. So after a change, do not use the booster in a
@racket[make-parallel-thread-pool] of more than one.

XGBoost keeps what a ranking objective or metric computed from the labels, weights and
groups of a DMatrix, and the order of the labels for @racket["survival:cox"] and
@racket["cox-nloglik"]. Where that is wrong for the new ones, the next round or score is an
error: make a new DMatrix. After a round or score that failed, XGBoost may have kept that or
not, so the next one is an error unless it is right for both.
}

@defproc[(dmatrix-set-group! [dm dmatrix?] [sizes numbers/c]) void?]{
Sets the number of rows of each query. The sizes must sum to the number of rows.
@racket[dmatrix-group-ptr] returns their running sums. After a ranking objective or
metric has used @racket[dm], make a new DMatrix instead, as for labels.
}

@deftogether[(@defproc[(dmatrix-set-feature-names! [dm dmatrix?] [names (listof string?)]) void?]
              @defproc[(dmatrix-set-feature-types! [dm dmatrix?] [types (listof string?)]) void?])]{
Set one name or type per feature; @racket['()] clears them. Names must be
distinct, without @litchar{[}, @litchar{]}, @litchar{<} or a NUL. A type is
@racket["int"], @racket["float"], @racket["i"], @racket["q"] or @racket["c"]. The data
of a feature that becomes @racket["c"] must be codes; in a DMatrix with categories or a
@racket[quantile-dmatrix], the features of this type cannot change.
}

@deftogether[(@defproc[(dmatrix-label [dm dmatrix?])
                       (or/c (listof real?) (listof (listof real?)))]
              @defproc[(dmatrix-base-margin [dm dmatrix?])
                       (or/c (listof real?) (listof (listof real?)))])]{
Return the labels or the margin: a number for each row, or a list of them if each row has
several.
}

@deftogether[(@defproc[(dmatrix-weight [dm dmatrix?]) (listof real?)]
              @defproc[(dmatrix-group-ptr [dm dmatrix?])
                       (listof exact-nonnegative-integer?)]
              @defproc[(dmatrix-feature-names [dm dmatrix?])
                       (listof string?)]
              @defproc[(dmatrix-feature-types [dm dmatrix?])
                       (listof string?)])]{
Read the corresponding metadata fields back as Racket data.
}

@defproc[(dmatrix-quantile-cut [dm dmatrix?])
         (values (listof exact-nonnegative-integer?) f32vector?)]{
Returns @racket[(values indptr data)] for the quantile cuts XGBoost computed
during hist-mode training. @racket[indptr] holds per-feature offsets into
@racket[data], whose final entry equals the total cut count.

A @racket[quantile-dmatrix] has them from the start. In another DMatrix they only exist after
at least one round of @racket["tree_method"] @racket["hist"] training; calling this before
training returns empty results.
}

@include-section["estimators.scrbl"]

@section{Training}

@defproc[(booster? [v any/c]) boolean?]{
Returns @racket[#t] when @racket[v] is a high-level Booster value produced by
@racket[train], @racket[load-model], or @racket[model-bytes->booster].
}

@defproc[(train [X (or/c dmatrix? data/c)]
                [#:labels labels labels/c #f]
                [#:weights weights row-values/c #f]
                [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                [#:missing missing real? +nan.0]
                [#:categorical categorical categorical/c #f]
                [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                [#:params params (or/c hash? (listof pair?)) '()]
                [#:rounds rounds exact-nonnegative-integer? 10]
                [#:evals evals (listof (cons/c string? any/c)) '()]
                [#:objective objective (or/c #f any/c) #f]
                [#:objective-fn objective-fn
                                (or/c #f (-> f32vector? dmatrix? (values numbers/c numbers/c)))
                                #f]
                [#:eta eta (or/c #f param-value/c) #f]
                [#:max-depth max-depth (or/c #f any/c) #f]
                [#:num-class num-class (or/c #f any/c) #f]
                [#:eval-metric eval-metric
                               (or/c #f string? symbol?
                                     (non-empty-listof (or/c string? symbol?)))
                               #f]
                [#:verbosity verbosity (or/c #f any/c) #f]
                [#:early-stopping-rounds early-stopping-rounds
                                         (or/c #f exact-positive-integer?)
                                         #f]
                [#:maximize? maximize? (or/c 'auto boolean?) 'auto]
                [#:verbose-eval verbose-eval (or/c boolean? exact-positive-integer?) #t]
                [#:metric-fn metric-fn
                             (or/c #f
                                   (-> f32vector? dmatrix?
                                       (or/c (cons/c string? real?)
                                             (non-empty-listof (cons/c string? real?)))))
                             #f]
                [#:callbacks callbacks (listof training-callback?) '()]
                [#:from from (or/c #f booster? path-string? bytes?) #f])
         booster?]{
Trains a Booster for @racket[rounds] boosting rounds.

@racket[X] is a DMatrix or anything @racket[dmatrix] accepts, with its labels in
@racket[labels]; only an @racket[objective-fn] does without them. The model keeps
the data's feature names and categories. The keywords from @racket[#:labels] to
@racket[#:unseen-category] are those of @racket[dmatrix], and an error for a DMatrix,
which has its data already. Ranking data, bounds and margins need a DMatrix. Only a ranking
objective trains with a weight for each query: another one needs a DMatrix without
@racket[#:group] and @racket[#:qid], or without the weights. With
@tt{lambdarank_unbiased}, no later round may have more rows than the first, or a longer query
where @tt{lambdarank_pair_method} is @tt{mean}.

An evaluation set in @racket[evals] is a name paired with a DMatrix. It may be a
table or DataFrame when @racket[X] is one and @racket[labels] names its columns; it is
then read as @racket[X] is. It needs labels, as many per row as the training data has, or
for a survival metric the bounds, even with @racket[#:verbose-eval #f]. The metrics
@tt{ams@"@"} and @racket["cox-nloglik"] take one label per row and a model with one output,
and @racket["mphe"] a label for each output.

@racketblock[
(train (load-dataset-table 'mtcars) #:labels "mpg" #:columns '("wt" "hp"))
(train df #:labels "price" #:weights "w" #:evals (list (cons "valid" valid-df)))]

@racket[params] is a hash, or an association list, where a parameter may be
repeated. A name is a string, symbol or keyword; the last two have underscores for
hyphens. A value is a @racketidfont{param-value/c}. A list of numbers is for
@tt{expectile_alpha}, @tt{quantile_alpha}, @tt{base_score} and @tt{monotone_constraints}:
@racket['(expectile_alpha 0.1 0.9)] is @racket[(cons 'expectile_alpha '(0.1 0.9))]. Write
any other list as XGBoost's string.

@racketblock[
(train dtrain
       #:params '((eta . 0.1)
                  (eval_metric . "rmse")
                  (eval_metric . "mae")
                  (monotone_constraints 1 0 -1)
                  (interaction_constraints . "[[0,1],[2]]")))
(train dtrain
       #:objective "reg:expectileerror"
       #:params '((expectile_alpha 0.1 0.5 0.9)))]

Some objectives give each row several numbers, or have a metric of their own, which early
stopping minimizes:

@tabular[#:style 'boxed
         #:column-properties '(left left left left)
         #:row-properties '(bottom-border ())
(list
 (list "Objective" "Parameter" "Value for each row" "Metric")
 (list @racket["reg:quantileerror"]
       @elem{@tt{quantile_alpha}, required, increasing, in [0, 1]}
       "a quantile for each"
       @tt{quantile})
 (list @racket["reg:expectileerror"]
       @elem{@tt{expectile_alpha}, required, increasing, in [0, 1]; if @tt{base_score} is a
             list, increasing too, or XGBoost replaces the later ones}
       @elem{an expectile for each, never crossing; @racket['margin] is before that step}
       @tt{expectile})
 (list @racket["reg:normal"]
       "none"
       "the mean and the logarithm of the variance"
       @tt{normal-nloglik})
 (list @racket["reg:squaredlog1perror"]
       "none; labels > -1"
       "one number for each label"
       @tt{rmsle}))]

The first three take one label for each row. A string of several alphas needs its brackets:
@racket["0.1,0.5"] trains one output for the first, as in Python.

Keyword conveniences such as @racket[#:objective] and @racket[#:max-depth] are
merged after @racket[params], so they override entries with the same XGBoost
parameter name. The metrics of @racket[#:eval-metric] are added to those in
@racket[params] instead.

The metrics are computed for every evaluation set after each round;
@racket[booster-eval-history] returns them. They are also printed to the current
output port: after every round, after every @racket[verbose-eval]-th and the last,
or never with @racket[#f]. Set names must be distinct, without a tab, newline or
NUL. A metric that XGBoost reports twice by one name, as it does @racket["error"]
and @racket["error@0.5"], is recorded once; Python appends both to one list.

With @racket[early-stopping-rounds], training stops when the last metric of the
last set has not improved for that many rounds. The model keeps all its trees;
@racket[#:iteration-range 'best] predicts with the best rounds. @racket['auto]
maximizes AUC, precision, MAP, NDCG, @tt{ams@"@"} and @tt{interval-regression-accuracy}, by
name, and minimizes any other metric;
@racket[maximize?] says so itself.

@racketblock[
(define model
  (train dtrain
         #:rounds 1000
         #:evals `(("train" . ,dtrain) ("valid" . ,dvalid))
         #:eval-metric '("mae" "rmse")
         #:early-stopping-rounds 20
         #:verbose-eval 100))
(predict model dtest #:iteration-range 'best)]

When @racket[#:objective-fn] is supplied, each round runs a Racket-side
custom objective: @racket[train] computes margin predictions, calls
@racket[(objective-fn preds dtrain)] with the DMatrix, which must return
@racket[(values grad hess)], each a @racketidfont{numbers/c}, and feeds those
gradients into one boosting iteration. Use @racket[#:rounds 0]
to construct a Booster bound to the DMatrix (and any
@racket[#:evals] entries) for manual stepping with
@racket[booster-update-one-iter!] or @racket[booster-train-one-iter!]. As in Python, it
predicts its first score, which comes from the labels and the objective, for every row. Give
the objective and its parameters to @racket[train]: the score stays when
@racket[booster-set-param!] sets another objective.

With @math{K} outputs, the vectors of @racket[objective-fn] and @racket[metric-fn] have
@math{K} numbers for each row, row by row. @racket[flatten] puts several labels per row
in the same order:

@examples[#:eval ev #:label #f
(require ffi/vector racket/list)

(define (squared-error margins dm)
  (define errors (map - (f32vector->list margins) (flatten (dmatrix-label dm))))
  (values errors (make-list (length errors) 1)))
(define own (train two #:objective-fn squared-error))
]

A @racket[metric-fn] is called after each round for each evaluation set, with the
predictions and the DMatrix, and returns a name and a number, or a list of them:

@racketblock[
(define (mean-bias predictions dm)
  (define errors (map - (f32vector->list predictions) (dmatrix-label dm)))
  (cons "bias" (/ (apply + errors) (length errors))))
(train dtrain
       #:evals `(("valid" . ,dvalid))
       #:metric-fn mean-bias)]

The predictions are those of @racket[predict] as an @racket[f32vector], one row after
another for several outputs; with an @racket[objective-fn] they are margins. The scores come after
XGBoost's own, so the last of them decides early stopping. Give @racket[maximize?]
then: @racket['auto] minimizes a metric named @racket["accuracy"]. The names must be
the same after every round, and differ from those of XGBoost's metrics. Scores are
recorded as they are; Python rounds them to six decimals.

The @racket[callbacks] are called around training and each round; see
@secref["reference-callbacks"].

With @racket[from], training continues: the rounds are added to those of a booster, a
file of @racket[save-model] or the bytes of @racket[booster->model-bytes], which is not
changed. The result is that of one training with all the rounds, except with
@tt{lambdarank_unbiased} or the @tt{shuffle} @tt{feature_selector} of @tt{gblinear}. A
booster also brings its random numbers; a file or bytes do not, so from those it is
another result too with sampled rows or columns, dropped trees, the @tt{random}
@tt{feature_selector}, or the @tt{mean} @tt{lambdarank_pair_method} for ranking.

@racketblock[
(define first-model
  (train dtrain #:rounds 10 #:max-depth 3))
(train dtrain #:rounds 10 #:from first-model)
(save-model first-model "model.ubj")
(train dtrain #:rounds 10 #:from "model.ubj" #:max-depth 3)]

A booster brings its parameters, which @racket[params] and the keywords change, and
its metrics, before those of @racket[eval-metric]. A file or bytes have only the
trees, the kind of booster and the objective: give the other parameters again. Among them
is @tt{multi_strategy}: without it, the new rounds of a @racket["multi_output_tree"] model
have one tree for each output. Another @tt{booster} than the model's is an error; Python
drops the earlier rounds without saying so. The data must have the model's feature names and number of features, and for
the model of an estimator the missing marker of its fit, or a ranker's queries; see
@secref["reference-estimators-save"]. Rounds are counted from 0 in callbacks
and printed scores, and @racket[booster-eval-history] has those of this call.
@racket[booster-best-iteration] counts the earlier rounds too; it is the earlier
model's until early stopping runs again, which begins with the first new round, even
if an earlier one was better.

The Booster keeps its DMatrices, those made from other data too, alive;
@racket[booster-cache] returns them.
}

@defproc[(booster) booster?]{
Creates a booster with no trees and no training data. Before its first round it has no
model: a prediction, an evaluation, a dump or @racket[save-model] raises
@racket[exn:fail:contract].
}

@defproc[(booster-cache [booster booster?]) (listof dmatrix?)]{
Returns the list of DMatrices the Booster retains alive (the training
DMatrix followed by any @racket[#:evals] DMatrices). Those of a fit, such as
@racket[xgb-regressor-fit], may be @racket[quantile-dmatrix]es, which have bins in place of the
values and do not work with all functions.
}

@defproc[(booster-eval-history [booster booster?]) eval-history/c]{
Returns the scores of the @racket[train] call that made @racket[booster]: for each
evaluation set, for each metric, one number per round. A model that was loaded or
sliced has none. In a callback, the model has the scores of the rounds so far.

@racketblock[
(~> model booster-eval-history (dict-ref "valid") (dict-ref "rmse"))]
}

@defthing[eval-history/c flat-contract?]{
Accepts an association list from the name of each evaluation set, in the order of
@racket[#:evals], to an association list from the name of each metric, in XGBoost's
order, to a list of flonums, one per round.
}

@defproc[(eval-history->dataframe [history (and/c eval-history/c pair?)]) dataframe?]{
Returns a DataFrame with one row per round, and columns such as
@racket["valid-rmse"].
}

@deftogether[(@defproc[(booster-best-iteration [booster booster?])
                       (or/c #f exact-nonnegative-integer?)]
              @defproc[(booster-best-score [booster booster?]) (or/c #f flonum?)])]{
Return the best round, counted from 0, and its score, or @racket[#f] without early
stopping. They are saved with the model, as the attributes
@racket["best_iteration"] and @racket["best_score"] of XGBoost's Python package.
}

@defproc[(booster-num-feature [booster booster?]) exact-nonnegative-integer?]{
Returns the number of features the Booster was trained on.
}

@defproc[(booster-boosted-rounds [booster booster?])
         exact-nonnegative-integer?]{
Returns how many boosting rounds the Booster has been trained for.
}

@defproc[(booster-reset! [booster booster?]) void?]{
Releases internal training caches without resetting the trained model.
@racket[booster-boosted-rounds] is unchanged after reset.
}

@defproc[(booster-slice [booster booster?]
                        [begin-layer exact-integer?]
                        [end-layer exact-integer?]
                        [step exact-positive-integer? 1])
         booster?]{
Returns a fresh Booster containing only the trees in the half-open layer
range from @racket[begin-layer] (inclusive) to @racket[end-layer]
(exclusive), @racket[0] for the end of the model: the first, and every @racket[step]-th
after it. The range must be of rounds that the model has. The result is independent of
@racket[booster] and shares no XGBoost-internal state; it has neither a best round nor an
evaluation history.
}

@defproc[(booster-set-param! [booster booster?]
                             [key any/c]
                             [value param-value/c])
         void?]{
Sets a single XGBoost parameter. Keys and values are coerced through the
same rules as @racket[train]'s @racket[#:params]. XGBoost checks each parameter when it is
set: set @tt{num_class} before an objective for classes. Give
@racket["reg:quantileerror"] and @racket["reg:expectileerror"] to @racket[train], with their
alphas: XGBoost forgets the alphas that are set before the objective.

After an error the model is as it was: it predicts the same and saves as the same bytes. A
parameter that does not fit a model with rounds is an error, here and in @racket[train] with
@racket[#:from]:

@itemlist[
 @item{another number of classes, labels or alphas, though not other alphas of the same
       number;}
 @item{an objective with other outputs, such as @racket["reg:squarederror"] for a model of
       three classes or of @racket["reg:normal"];}
 @item{another kind of booster;}
 @item{a @tt{base_score} that is not above 0 for @racket["survival:aft"], or an infinite
       @tt{lambda} for @tt{gblinear}.}]

A new booster refuses the last of these in its first round, and @tt{num_trees} here: that is the
number of trees that a model has. For a forest, set @tt{num_parallel_tree}.

With a @tt{process_type} of @racket["update"], rounds change the trees of the model and add
none. The model has no rounds then, and predicts its first score. Each round updates the trees
of the next old one and adds them, so train as many rounds as the model had:

@racketblock[
(define rounds (booster-boosted-rounds model))
(define refreshed
  (train dnew
         #:from model
         #:rounds rounds
         #:params '((process_type . "update") (updater . "refresh"))))]

XGBoost goes back to the updaters of the @tt{tree_method} with each change of the parameters, so
name @racket["refresh"] or @racket["prune"] in each. These are errors:

@itemlist[
 @item{an update of a model with @tt{dart}'s weights, of trees that give several outputs, as
       with the @tt{multi_strategy} @racket["multi_output_tree"], or of rounds that differ in
       the number of trees;}
 @item{until all rounds are updated, another number of outputs, kind of booster or
       @tt{num_parallel_tree}, or that @tt{multi_strategy};}
 @item{a round after one that failed, as the model may have lost trees. Load it again.}]
}

@defproc[(booster-update-one-iter! [booster booster?]
                                   [iter exact-integer?]
                                   [dtrain dmatrix?])
         void?]{
Runs one XGBoost-built-in objective boosting round on @racket[dtrain].
}

@defproc[(booster-train-one-iter! [booster booster?]
                                  [iter exact-integer?]
                                  [dtrain dmatrix?]
                                  [gradient numbers/c]
                                  [hessian numbers/c])
         void?]{
Runs one custom-objective boosting round using user-supplied gradient and
Hessian vectors. Both vectors must have one entry per row of
@racket[dtrain] (or per row times num-class for multiclass objectives), which must have
rows. A round that is refused for the gradient gives a new booster no first score.
}

@subsection[#:tag "reference-cv"]{Cross-Validation}

@defproc[(cv [X (or/c dmatrix? data/c)]
             [#:labels labels labels/c #f]
             [#:weights weights row-values/c #f]
             [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
             [#:ncol ncol (or/c #f exact-positive-integer?) #f]
             [#:missing missing real? +nan.0]
             [#:categorical categorical categorical/c #f]
             [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
             [#:params params (or/c hash? (listof pair?)) '()]
             [#:rounds rounds exact-nonnegative-integer? 10]
             [#:folds folds (or/c exact-integer? (non-empty-listof fold/c)) 3]
             [#:stratified? stratified? any/c #f]
             [#:shuffle? shuffle? any/c #t]
             [#:random-state random-state (integer-in 0 2147483647) 0]
             [#:keep-models? keep-models? any/c #f]
             [#:early-stopping-rounds early-stopping-rounds
                                      (or/c #f exact-positive-integer?)
                                      #f]
             [#:maximize? maximize? (or/c 'auto boolean?) 'auto]
             [#:verbose-eval verbose-eval (or/c boolean? exact-positive-integer?) #f]
             [#:objective objective (or/c #f any/c) #f]
             [#:objective-fn objective-fn
                             (or/c #f (-> f32vector? dmatrix? (values numbers/c numbers/c)))
                             #f]
             [#:metric-fn metric-fn
                          (or/c #f
                                (-> f32vector? dmatrix?
                                    (or/c (cons/c string? real?)
                                          (non-empty-listof (cons/c string? real?)))))
                          #f]
             [#:callbacks callbacks (listof training-callback?) '()]
             [#:eta eta (or/c #f param-value/c) #f]
             [#:max-depth max-depth (or/c #f any/c) #f]
             [#:num-class num-class (or/c #f any/c) #f]
             [#:eval-metric eval-metric
                            (or/c #f string? symbol?
                                  (non-empty-listof (or/c string? symbol?)))
                            #f]
             [#:verbosity verbosity (or/c #f any/c) #f])
         cv-result?]{
Trains a booster for each fold on the rows outside it, and scores all of them after each
round. The keywords that @racket[train] has mean the same here, but nothing is printed
unless @racket[verbose-eval] asks for it. See @secref["cross-validation"] for examples.

With a number of @racket[folds], from 2 to the number of rows, the rows are shuffled and
divided into parts whose sizes differ by at most one, the larger first. The same
@racket[random-state] draws the same folds. With @racket[stratified?], each class has
its share in each fold, by scikit-learn's rule; the labels must be the numbers of
classes, one for each row. Without @racket[shuffle?], the rows are taken in order.
Python's random numbers are others, so the same seed gives other folds there.

Or give the folds. Each @racketidfont{fold/c} is a list or vector of the rows to test,
where the others are trained on, or a pair of two: the rows to train on, and those to
test. The two of a pair may overlap, and repeat rows.

The @racket[categorical] columns of a table are coded before the rows are divided. So
every fold, and its booster, has the categories of the whole table, also those that none
of its rows has.

A DMatrix has its rows' weights, margins and bounds, and the features' names, types,
categories and weights, in every fold. Ranking data is divided by query: a number of @racket[folds]
counts queries, a fold that is given must have whole queries, with their rows in order,
and @racket[stratified?] is an error. The weights of the queries are kept, and must be
one for each query. Python refuses folds that are given for ranking data.

With @racket[early-stopping-rounds], training stops when the mean over the folds of the
last metric for the held-out rows has not improved for that many rounds. The scores
after the best round are then left out, also when another @racket[#:after-iteration]
procedure stops first. If the rounds run out, or a @racket[#:before-iteration] procedure
stops, all are kept. Without early stopping a procedure can stop the training too, and
all scores are kept; Python raises an error after such a stop.

The metrics of @racket[eval-metric] are added to those of @racket[params], and come after
them, so its last one decides early stopping if there is no @racket[metric-fn]. Python's
@tt{metrics} replaces those of the parameters.

A @racket[metric-fn] is called for the rows that each fold trains on and for those that
it tests, and must give every fold the same names. As in @racket[train], its scores are
not rounded, and come after XGBoost's own of the same set; Python has those of both sets
at the end.

Python's @tt{fpreproc} and @tt{show_stdv} have no counterpart.

The folds are trained in turn, round by round. A fold's model is the one that
@racket[train] gives for its rows alone. See @secref["reference-callbacks"] for what the
@racket[callbacks] get.
}

@defstruct*[cv-result ([scores (listof (cons/c string? (listof flonum?)))]
                       [best-iteration (or/c #f exact-nonnegative-integer?)]
                       [best-score (or/c #f flonum?)]
                       [folds list?]
                       [models (or/c #f (listof booster?))])
            #:transparent #:omit-constructor]{
What @racket[cv] returns. The @racket[scores] are an association list from Python's
names to a number for each round: the mean over the folds, and the standard deviation as
NumPy computes it. Two such names are @racket["test-rmse-mean"] and
@racket["test-rmse-std"].

The best round is counted from 0; it and its mean score are @racket[#f] without early
stopping. The @racket[folds] are the rows tested in each, or the folds that were given,
and can be the @racket[#:folds] of another @racket[cv]. The @racket[models] are the
folds' boosters with @racket[#:keep-models?], and otherwise @racket[#f]. Each has all its
rounds, its fold's scores in @racket[booster-eval-history], and its two DMatrices in
@racket[booster-cache]; @racket[booster-best-iteration] and @racket[booster-best-score]
are the result's, for all folds.
}

@defproc[(cv-result->dataframe [result cv-result?]) dataframe?]{
Returns a DataFrame with a column for each entry of the scores, and a row for each round.
}

@subsection[#:tag "reference-callbacks"]{Callbacks}

@defproc[(training-callback? [v any/c]) boolean?]{
Returns @racket[#t] when @racket[v] is a callback for the @racket[#:callbacks] of
@racket[train] and @racket[cv].
}

@defproc[(training-callback
          [#:before-training before-training (-> model/c any) void]
          [#:before-iteration before-iteration
                              (-> model/c
                                  exact-nonnegative-integer?
                                  (listof (cons/c string? (listof (cons/c string? score/c))))
                                  (or/c boolean? void?))
                              void]
          [#:after-iteration after-iteration
                             (-> model/c
                                 exact-nonnegative-integer?
                                 (listof (cons/c string? (listof (cons/c string? score/c))))
                                 (or/c boolean? void?))
                             void]
          [#:after-training after-training (-> model/c (or/c booster? void?)) void])
         training-callback?]{
Makes a callback of procedures. Those of a round get the model, the round, counted
from 0, and scores: an association list from the name of each evaluation set to one from
the name of each metric to its score. They are the round's own after it, and those of
the round before it in @racket[before-iteration], where round 0 has @racket['()].
Training stops when one returns @racket[#t]; @racket[#f] and void go on.

@racketblock[
(train dtrain
       #:evals `(("valid" . ,dvalid))
       #:callbacks
       (list (training-callback
              #:after-iteration
              (lambda (model round scores)
                (~> scores (dict-ref "valid") (dict-ref "rmse") (< 0.1))))))]

For the scores so far, call @racket[booster-eval-history] on the model. It takes time in
proportion to the rounds.

In @racket[train], @racketidfont{model/c} is a @racket[booster?] and
@racketidfont{score/c} a @racket[flonum?]. In @racket[cv], the model is the list of the
folds' boosters, and a score the pair of the mean and the standard deviation over them;
the sets are @racket["train"] and @racket["test"]:

@racketblock[
(cv dtrain
    #:callbacks
    (list (training-callback
           #:after-iteration
           (lambda (models round scores)
             (define score (~> scores (dict-ref "test") (dict-ref "rmse")))
             (< (car score) 0.1)))))]

All callbacks are called, in the order of the list, even after one of them stops;
printing and @racket[#:early-stopping-rounds] come last. Python has no fixed order,
and skips the others.

After @racket[before-iteration] stops, the round does not run. The scores are empty
without evaluation sets. A booster that @racket[after-training] returns replaces the
model. It keeps its own evaluation history; one without gets that of the training,
except the model of @racket[#:from], which never changes. In @racket[cv] it returns
void. An exception or an escape from a procedure ends the training, and calls no other.
}

@defproc[(early-stopping [#:rounds rounds exact-positive-integer?]
                         [#:data-name data-name (or/c #f string?) #f]
                         [#:metric-name metric-name (or/c #f string?) #f]
                         [#:maximize? maximize? (or/c 'auto boolean?) 'auto]
                         [#:min-delta min-delta (>=/c 0) 0]
                         [#:save-best? save-best? any/c #f])
         training-callback?]{
Stops as @racket[#:early-stopping-rounds] does, by the given evaluation set and
metric, or the last ones. An improvement must be larger than @racket[min-delta]. With
@racket[save-best?], @racket[train] returns the rounds up to the best by that set and
metric only, in a model that keeps no DMatrix alive; a @tt{gblinear} model cannot do
this. If no round runs, it returns the whole model. In @racket[cv] it goes by the mean,
and @racket[save-best?] is an error.

@racketblock[
(train dtrain
       #:rounds 1000
       #:evals `(("train" . ,dtrain) ("valid" . ,dvalid))
       #:eval-metric '("mae" "rmse")
       #:callbacks
       (list (early-stopping #:rounds 20 #:metric-name "mae" #:save-best? #t)))]
}

@defproc[(learning-rate-scheduler
          [rates (or/c (-> exact-nonnegative-integer? (>=/c 0)) (listof (>=/c 0)))])
         training-callback?]{
Sets the learning rate before each round, to the round's entry in a list or what a
procedure returns for the round. A list needs an entry for every round. A rate must be
finite. In @racket[cv] it is set for every fold.

@racketblock[
(define (rate round)
  (* 0.3 (expt 0.99 round)))
(train dtrain #:rounds 100 #:callbacks (list (learning-rate-scheduler rate)))]
}

@defproc[(training-checkpoint [directory path-string?]
                              [#:name name string? "model"]
                              [#:interval interval exact-positive-integer? 100])
         training-callback?]{
Saves the model in @racket[directory], which must exist, after each round whose number,
counted from 0, is a multiple of @racket[interval], but not after round 0. With an
interval of 2, the files of 7 rounds are
@filepath{model_2.ubj}, @filepath{model_4.ubj} and @filepath{model_6.ubj}, with 3, 5
and 7 rounds; with the default interval, 100 rounds write no file, and 101 write the
first. The number in the name counts the earlier rounds of @racket[#:from] too. The
@racket[name] cannot have a directory or a NUL. A file appears when it is complete.
In @racket[cv] it is an error.

@racketblock[
(train dtrain
       #:rounds 1000
       #:max-depth 3
       #:callbacks (list (training-checkpoint "checkpoints")))
(train dtrain #:rounds 99 #:max-depth 3 #:from "checkpoints/model_900.ubj")]
}

The last three callbacks can be used for one training after another, but not for two
at once.

@section{Booster Attributes and Configuration}

@deftogether[(@defproc[(booster-set-attr! [booster booster?]
                                          [key string?] [value string?]) void?]
              @defproc[(booster-attr [booster booster?] [key string?])
                       (or/c #f string?)]
              @defproc[(booster-attr-names [booster booster?])
                       (listof string?)]
              @defproc[(booster-delete-attr! [booster booster?] [key string?])
                       void?])]{
Read, write, list, and delete user-defined string attributes on
@racket[booster]. @racket[booster-attr] returns @racket[#f] when the key is
absent. @racket[booster-set-attr!] refuses the key @racket["xgboost-rkt:categories"], as
the categories of another model would give wrong codes; see
@secref["reference-categories"].
}

@deftogether[(@defproc[(booster-set-feature-names! [booster booster?]
                                                   [names (listof string?)])
                       void?]
              @defproc[(booster-set-feature-types! [booster booster?]
                                                   [types (listof string?)])
                       void?]
              @defproc[(booster-feature-names [booster booster?])
                       (listof string?)]
              @defproc[(booster-feature-types [booster booster?])
                       (listof string?)])]{
Read and write the feature-name and feature-type metadata stored on
@racket[booster]. The names must be as @racket[dmatrix-set-feature-names!] takes
them, and the types as @racket[dmatrix-set-feature-types!] does, but their number is not
checked; @racket['()] clears them.
}

@defproc[(booster-config [booster booster?]) string?]{
Returns @racket[booster]'s configuration as a JSON string. The shape is
XGBoost's wire format; treat it as opaque.
}

@defproc[(booster-set-config! [booster booster?] [config string?]) void?]{
Loads a JSON configuration produced by @racket[booster-config]. For a model that
has trained or was loaded, one of another objective or another number of outputs is an error,
and so is one whose biases of @tt{lambdarank_unbiased} are for more places of a query than
those that the model learns.
After an error the model is as it was.
}

@defproc[(booster-dump [booster booster?]
                       [#:format format (or/c "text" "json" "dot") "text"]
                       [#:with-stats? with-stats? any/c #f]
                       [#:feature-names feature-names (or/c #f (listof string?)) #f]
                       [#:feature-types feature-types (or/c #f (listof string?)) #f])
         (listof string?)]{
Returns one string per tree in @racket[booster]. Pass
@racket[#:feature-names] and @racket[#:feature-types] together to substitute
human-readable names into the dump. The names may have any character but NUL; the types
are those of @racket[dmatrix-set-feature-types!].

A model without rounds gives @racket['()]. A linear model, with the booster @tt{gblinear}, has
no trees, and gives one string with its coefficients. Without rounds it has none, or zeros once it
has predicted.
}

@defproc[(booster-feature-score [booster booster?]
                                [#:importance-type importance-type string?
                                                   "weight"]
                                [#:feature-names feature-names
                                                 (or/c #f (listof string?))
                                                 #f]
                                [#:config config (or/c #f string?) #f])
         (hash/c symbol? any/c)]{
Returns a hash with keys @racket['features], @racket['shape], and
@racket['scores] describing per-feature importance. Pass
@racket[#:importance-type] to choose @racket["weight"], @racket["gain"], or
similar XGBoost importance modes.

The scores of a linear model are its coefficients, and it is an error if it has none yet.
}

@defproc[(trees->dataframe [model model/c]) dataframe?]{
Returns the trees of @racket[model], a booster or the result of a fit, as a Polars DataFrame:
a row for each node, with the columns of Python's @tt{trees_to_dataframe}, sorted by
@tt{Tree}, @tt{Node} and @tt{Target}.

@itemlist[
 @item{@tt{Tree}, @tt{Target} and @tt{Node} are numbers from 0, and @tt{ID} is
  @racket["tree-node"]. @tt{Target} is the output that the tree adds to. A leaf of a
  @racket["multi_output_tree"] has a row for each output, and its splits have a null.}
 @item{@tt{Feature} is the name of a feature, or @racket["Leaf"].}
 @item{A row whose number is less than @tt{Split} goes to the node @tt{Yes}, others to
  @tt{No}, and a missing value to @tt{Missing}. Both numbers are compared as 32-bit floats.}
 @item{A split of categories has their codes in @tt{Category}, and goes to @tt{Yes} for these.
  @racket[booster-categories] has the names, in the order of the codes.}
 @item{A split of a boolean column has a null in @tt{Split}. @tt{No} is the branch of missing
  values and @tt{Yes} the other one, whichever is true. @racket[plot-tree] shows the
  condition.}
 @item{@tt{Gain} is the gain of a split, or the value of a leaf. With dropout, as in
  @racket["dart"], a leaf's value is without the weight of its tree. @tt{Cover} is the sum
  of the second derivatives of the node's rows.}]

A linear model has no trees, and is an error.
}

@section[#:tag "reference-plots"]{Plots}

@defmodule[xgboost/plot]

@racketmodname[xgboost] does not export these, so that it does not load the plot library. Each
picture is a @racket[pict?]. On Linux they need the libraries cairo and pango, and a font, but
no display.

@defproc[(plot-importance [model model/c]
           [#:importance-type importance-type
            (or/c "weight" "gain" "cover" "total_gain" "total_cover") "weight"]
           [#:max-num-features max-num-features (or/c #f exact-positive-integer?) #f]
           [#:show-values? show-values? any/c #t]
           [#:values-format values-format (-> real? string?) _four-digits]
           [#:title title (or/c #f string?) "Feature importance"]
           [#:x-label x-label (or/c #f string?) "Importance score"]
           [#:y-label y-label (or/c #f string?) "Features"]
           [#:width width exact-positive-integer? (plot-width)]
           [#:height height (or/c #f exact-positive-integer?) #f]
           [#:out-file out-file (or/c #f image-path/c) #f]) pict?]{
Draws a bar for each feature that has a score in @racket[booster-feature-score], the largest
on top, or only the @racket[max-num-features] largest. @racket[values-format] writes the
number beside a bar, by default with four significant digits. A @racket[height] of
@racket[#f] is @racket[(plot-height)], or more if the names need it, up to 32,767 pixels:
a PNG file cannot be larger.

A name wider than two fifths of the picture is shortened in the middle. Names that would look
the same are shortened at the start and end instead. A larger @racket[width] shows more.

A linear model has only @racket["weight"], its coefficients, and is an error if it has several
outputs. A model without scores, such as one without splits, is an error too.

@racket[out-file] also writes the picture to a file.
}

@defproc[(importance-renderers [model model/c]
           [#:importance-type importance-type
            (or/c "weight" "gain" "cover" "total_gain" "total_cover") "weight"]
           [#:max-num-features max-num-features (or/c #f exact-positive-integer?) #f]
           [#:show-values? show-values? any/c #t]
           [#:values-format values-format (-> real? string?) _four-digits])
         (listof renderer2d?)]{
Returns the renderers of @racket[plot-importance], without the labels of the axes, for
@racket[plot-pict] and to combine with others. They are for a picture as wide as
@racket[(plot-width)]. With others, turn off the numbers of the y axis, which would mix with
the names:

@racketblock[
(parameterize ([plot-y-ticks no-ticks])
  (plot-pict (list (importance-renderers model) (vrule 10))))]
}

@defproc[(plot-tree [model model/c]
           [#:tree-idx tree-idx exact-nonnegative-integer? 0]
           [#:with-stats? with-stats? any/c #f]
           [#:rankdir rankdir (or/c "TB" "LR") "TB"]
           [#:out-file out-file (or/c #f image-path/c) #f]) pict?]{
Draws the tree of number @racket[tree-idx], from 0, without Graphviz. A model of several classes
has a tree for each class in every round.

A box has the condition of a split, or the value of a leaf. A row for which the condition is true
takes the branch @tt{yes}, and one without a value the branch that is @tt{missing} too. A
threshold has six significant digits, or all of its whole part if that is longer, and an exponent
from 10,000,000,000 on. Other numbers have four digits.

A split of categories has their names, or their codes if the model does not have the names. It
shows at most five, and how many more there are, as does a leaf with several values. The condition
on a boolean column is @tt{flag is false}. A split that only separates the rows with a value from
those without has @tt{flag is true or false}, or @tt{flag is neither true nor false}. A name with a
control character, or that could be read as something else, is written as @racket[write] does. Long
names are shortened.

@racket[with-stats?] adds the @tt{Gain} and @tt{Cover} of @racket[trees->dataframe], which has all
of a tree in full.

@racket[rankdir] is @racket["TB"], downwards, or @racket["LR"], to the right, which suits trees
deeper than three. A picture of more than 32,767 pixels in width or height is an error, unless
@racket[out-file] has it in another format than PNG. A model without trees is an error too.

@racket[out-file] also writes the picture to a file.
}

@defproc[(plot-eval-history [history (or/c model/c eval-history/c)]
           [#:metric metric (or/c #f string?) #f]
           [#:title title (or/c #f string?) (plot-title)]
           [#:width width exact-positive-integer? (plot-width)]
           [#:height height (or/c #f exact-positive-integer?) #f]
           [#:out-file out-file (or/c #f image-path/c) #f]) pict?]{
Draws the scores of each evaluation set by round, for a trained model or for what
@racket[booster-eval-history] returned. Each metric has a plot of @racket[width] and
@racket[height], one below the other. With @racket[metric] there is only that one. A
@racket[height] of @racket[#f] is @racket[(plot-height)], or more if the legend needs it. A
picture of more than 32,767 pixels in width or height is an error, unless @racket[out-file] has it
in another format than PNG.

A dotted line marks the best round of a model if the training that gave the scores had early
stopping. The rounds
of a model that continues another, with @racket[#:from], follow those of the other. A score
that is not a finite number leaves a gap. Long names are shortened.

A model that was loaded, sliced or trained without evaluation sets has no scores, and is an
error.

@racket[out-file] also writes the picture to a file.
}

@defproc[(eval-history-renderers [history (or/c model/c eval-history/c)]
           [#:metric metric (or/c #f string?) #f])
         (listof renderer2d?)]{
Returns the renderers of the plot of one metric, by default the first, for @racket[plot-pict] and
to combine with others:

@racketblock[
(plot-pict (list (eval-history-renderers model #:metric "rmse") (vrule 10)))]

For a logarithmic axis, set @racket[plot-y-transform] around both calls.
}

@defthing[image-path/c flat-contract?]{
The path of a picture: a @racket[path-string?] that ends in @filepath{.png},
@filepath{.pdf}, @filepath{.svg} or @filepath{.eps}, in capitals or not. An existing file is
replaced once all of the new picture is written.
}

@section{Prediction}

@defproc[(predict [booster booster?]
                  [X (or/c dmatrix? data/c)]
                  [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                  [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                  [#:missing missing real? +nan.0]
                  [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                  [#:validate-features? validate-features? any/c #t]
                  [#:base-margin base-margin base-margin/c #f]
                  [#:output output (or/c 'value 'margin 'contribs
                                          'approx-contribs 'interactions 'leaf)
                            'value]
                  [#:iteration-range iteration-range
                                     (or/c (cons/c exact-nonnegative-integer?
                                                   exact-nonnegative-integer?)
                                           'best)
                                     '(0 . 0)]
                  [#:as as (or/c 'list 'f32vector 'predictions) 'list])
         (or/c list? f32vector? predictions?)]{
Predicts for each row of @racket[X], a DMatrix or anything @racket[dmatrix]
accepts. @racket[ncol], @racket[columns], @racket[missing] and
@racket[unseen-category] are as in @racket[dmatrix], and an error for a DMatrix. A table
or DataFrame is read by the model's categories.

@racket[X] must have the model's feature names in the model's order, if both have
names, and its categories. @racket[columns] selects the features;
@racket[#:validate-features? #f] skips the check, and takes codes as they are. See
@secref["reference-feature-names"] and @secref["reference-categories"].

@racketblock[
(predict model df #:columns (booster-feature-names model))]

The result has one entry per row: a flonum, or a list where a row has several, such
as the probabilities of a @racket["multi:softprob"] model. @racket[#:as 'f32vector]
gives the numbers in one flat vector, row by row, and @racket[#:as 'predictions] adds
their shape.

@racketblock[
(predict model X)
(predictions-shape (predict model X #:as 'predictions #:output 'contribs))]

The shape is that of the array Python returns, for @math{n} rows, @math{F}
features, @math{T} trees and @math{K} outputs, which are the classes, labels, quantiles or
expectiles of the model, or the mean and the logarithm of the variance:

@tabular[#:style 'boxed #:column-properties '(left left left) #:row-properties '(bottom-border ())
(list
 (list @elem{@racket[output]} "One output" @elem{@math{K} outputs})
 (list @elem{@racket['value]} @math{(n)} @elem{@math{(n K)}; @racket["multi:softmax"]: @math{(n)}, the class})
 (list @elem{@racket['margin]} @math{(n)} @math{(n K)})
 (list @elem{@racket['contribs], @racket['approx-contribs]} @math{(n F+1)} @math{(n K F+1)})
 (list @racket['interactions] @math{(n F+1 F+1)} @math{(n K F+1 F+1)})
 (list @elem{@racket['leaf]} @elem{@math{(n T)}, or @math{(n)} for one tree} @math{(n T)}))]

A @racket["reg:quantileerror"] model sorts the quantiles of a row in @racket['value]. In
@racket['margin] they are in the order of @tt{quantile_alpha}, and may cross.

@racket['approx-contribs] is an error for a model with trees of several outputs, those of
@racket["multi_output_tree"]. A @racket["gblinear"] model has contributions,
but no interactions or leaves.

Data without rows gives @racket['()], of shape @racket['(0)]. Contributions and
interactions need a DMatrix with all of the model's features. A model that has had no round
does not predict.

@racket[iteration-range] is a pair of the first round and the one after the last;
an end of @racket[0] is the last round, and @racket['best] stands for the rounds up
to @racket[booster-best-iteration], for a model trained with early stopping. A range
past the last round is an error, and so is one without rounds, for which Python returns
the base score. Contributions, interactions and leaves begin at round 0: for later
rounds, use @racket[booster-slice]. A @racket["gblinear"] model has only its last round,
so any range but all of its rounds is an error; Python uses the last round instead.

@racketblock[
(predict model X #:iteration-range '(10 . 20))
(predict model X #:iteration-range 'best)]

@racket[base-margin] is the raw score to start from, instead of the model's base
score. It has a number for each row and output, as the @racket['margin] prediction of a
model with as many outputs has. A column that it names is not a feature. A DMatrix has
its own.
}

@defstruct*[predictions ([vector f32vector?] [shape (listof exact-nonnegative-integer?)])
            #:transparent]{
The result of a prediction with @racket[#:as 'predictions]: the numbers in
row-major order, and their shape, which is that of the array Python returns.}

@defproc[(inplace-predict [booster booster?]
                          [X data/c]
                          [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                          [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                          [#:missing missing real? +nan.0]
                          [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                          [#:validate-features? validate-features? any/c #t]
                          [#:base-margin base-margin base-margin/c #f]
                          [#:output output (or/c 'value 'margin) 'value]
                          [#:iteration-range iteration-range
                                             (or/c (cons/c exact-nonnegative-integer?
                                                           exact-nonnegative-integer?)
                                                   'best)
                                             '(0 . 0)]
                          [#:as as (or/c 'list 'f32vector 'predictions) 'list])
         (or/c list? f32vector? predictions?)]{
As @racket[predict], without building a DMatrix; only values and margins. A
@racket["gblinear"] model does not predict in place.
}

@deftogether[(@defproc[(inplace-predict-csr [booster booster?]
                                            [indptr u64vector?]
                                            [indices u32vector?]
                                            [values f32vector?]
                                            [ncol exact-positive-integer?]
                                            [#:missing missing real? +nan.0]
                                            [#:validate-features? validate-features? any/c #t]
                                            [#:base-margin base-margin base-margin/c #f]
                                            [#:output output (or/c 'value 'margin) 'value]
                                            [#:iteration-range iteration-range
                                                               (or/c (cons/c exact-nonnegative-integer?
                                                                             exact-nonnegative-integer?)
                                                                     'best)
                                                               '(0 . 0)]
                                            [#:as as (or/c 'list 'f32vector 'predictions) 'list])
                       (or/c list? f32vector? predictions?)]
              @defproc[(inplace-predict-columns [booster booster?]
                                                [columns (non-empty-listof f32vector?)]
                                                [#:missing missing real? +nan.0]
                                                [#:validate-features? validate-features? any/c #t]
                                                [#:base-margin base-margin base-margin/c #f]
                                                [#:output output (or/c 'value 'margin) 'value]
                                                [#:iteration-range iteration-range
                                                                   (or/c (cons/c exact-nonnegative-integer?
                                                                                 exact-nonnegative-integer?)
                                                                         'best)
                                                                   '(0 . 0)]
                                                [#:as as (or/c 'list 'f32vector 'predictions) 'list])
                       (or/c list? f32vector? predictions?)])]{
As @racket[inplace-predict], for the data of @racket[csr->dmatrix] or
@racket[columns->dmatrix]. Such data has no names, and codes for its categories, which
a model that has the categories takes only with @racket[#:validate-features? #f].
}

@section{Evaluation}

@defproc[(booster-eval-one-iter [booster booster?]
                                [iter exact-integer?]
                                [evals (listof (cons/c string? dmatrix?))])
         string?]{
Evaluates @racket[booster] at @racket[iter] for the named DMatrices in
@racket[evals], returning XGBoost's metric line. The sets are as in @racket[train], with
one label per row or as many as the model has outputs.
}

@defproc[(parse-eval-line [line string?]) (hash/c string? real?)]{
Parses an XGBoost metric line into a hash from @racket["name-metric"] strings
to flonums.
}

@section{Model IO}

@defproc[(save-model [booster booster?] [path path-string?]) void?]{
Saves @racket[booster] to @racket[path]. XGBoost chooses the model format from
the file extension.
}

@defproc[(load-model [path path-string?]) booster?]{
Loads a Booster from @racket[path], a JSON or UBJSON file or a pipe.

Load models from trusted sources only, here and with @racket[model-bytes->booster],
@racket[bytes->booster] and the @racket[#:from] of @racket[train]. A model that is cut off,
that has values nested more than 64 deep, or whose nodes, features, categories, outputs or
iterations are not in the model, raises @racket[exn:fail:contract]. Other damage can
change the predictions or, seldom, still end the process.
}

@defproc[(booster->model-bytes [booster booster?]
                               [#:format format (or/c "json" "ubj") "ubj"])
         bytes?]{
Serializes @racket[booster] to bytes in JSON or UBJSON format. For the full
training state, see @racket[booster->bytes].
}

@defproc[(model-bytes->booster [data bytes?]) booster?]{
Loads a Booster from bytes produced by @racket[booster->model-bytes].
}

@section{Booster Snapshots}

@racket[save-model] / @racket[load-model] persist only the trained tree
ensemble. A snapshot also has the parameters, but not the state of the random
numbers: a restored Booster trains on as the original would only if the
training draws no random samples.

@defproc[(booster->bytes [booster booster?]) bytes?]{
Serializes the trees, the attributes and the parameters of @racket[booster].
}

@defproc[(bytes->booster [data bytes?]) booster?]{
Reconstructs a Booster from bytes produced by @racket[booster->bytes]. The
restored Booster has an empty DMatrix cache; pass training data explicitly
to @racket[booster-update-one-iter!] when resuming.
}

@section{Version}

@defproc[(xgboost-version) string?]{
Returns the linked XGBoost version string.
}

@defproc[(xgboost-build-info) string?]{
Returns XGBoost build information as a JSON string. @racket["CUDA_VERSION"] tells the CUDA
builds apart, as @tt{[13, 3]}; the CPU build does not have it.
}

@defproc[(cuda-available?) boolean?]{
Returns @racket[#t] when the loaded XGBoost was compiled with CUDA support (the
@racket["USE_CUDA"] key of @racket[xgboost-build-info] is set). It does not say
whether the machine has a GPU: where there is none, a build with CUDA support
warns and trains on the CPU.
}

@section{The CUDA Build}

@commandline{racket -l- xgboost/fetch-cuda}

Downloads the CUDA build of XGBoost that fits this machine from PyPI, checks its SHA-256,
and installs it in @filepath{xgboost-cuda} under @racket[(find-system-path 'addon-dir)], for
every later @racket[(require xgboost)] of the same user. It downloads nothing if there is an
intact copy that works, there or in the directory of an installation-wide package. Where no
GPU answers, it keeps a copy that the driver, if any, can run, and otherwise takes the CUDA 12
build; @envvar{XGBOOST_DEVICE}, as @litchar{cuda12} or @litchar{cuda13}, names one. It exits with
status 1, and leaves the build in use as it is, if it fails or the platform is not x86_64
Linux. @secref["gpu-training"] says which build fits, and when @exec{raco pkg install xgboost}
does the same by itself. To free the space, delete the directory.

@section{Process Configuration}

@defproc[(xgboost-global-config) string?]{
Returns XGBoost's process-global configuration as a JSON string. A parallel thread, one with
@racket[#:pool], has its own.
}

@defproc[(xgboost-set-global-config! [config string?]) void?]{
Sets XGBoost's process-global configuration from a JSON string, or in a parallel thread its own.
}

@defproc[(xgboost-register-log-callback! [callback (or/c #f (-> string? any/c))])
         void?]{
Registers a process-global XGBoost log callback, replacing any earlier one.
Passing @racket[#f] unregisters it and restores XGBoost's default sink, which
writes to standard error.

The callback receives log messages as strings. XGBoost never calls it
directly: lines are queued while a native call runs and delivered, in order,
on the calling Racket thread after that call returns, before the
@racketmodname[xgboost] function that made it returns. Every queued line is
delivered even if the callback raises. If the native call failed, its error is
raised and the callback's exceptions are dropped; otherwise the callback's
first exception is re-raised after the last line. Lines logged by XGBoost's own
worker threads go to its default sink.

A callback may call @racketmodname[xgboost] itself. The lines those calls log
are delivered after the batch being delivered, in the order they were logged,
never from inside the callback's own invocation. Lines logged while those
lines are being delivered are dropped, so a callback that logs on every line
still returns. A thread that the callback starts is not part of this: its calls
deliver their own lines. So a callback must not wait for a thread whose own
calls always log: each of those lines starts another such thread, without end.

A parallel thread, one with @racket[#:pool], gets the lines of its own calls in
the same way. Capture assumes that one place at a time has a callback: to
unregister it ends the capture in all of them.
}

@(close-xgboost-eval ev)
