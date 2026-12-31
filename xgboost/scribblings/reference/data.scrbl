#lang scribble/manual

@(require "common.rkt")

@title[#:tag '("reference-data" "Data")]{Data}

@section[#:tag "reference-input"]{Input}

@racket[dmatrix], @racket[train], @racket[predict] and @racket[inplace-predict]
read the same data. The contracts of this reference use these names, which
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

@section[#:tag "reference-feature-names"]{Feature Names}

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

@section[#:tag "reference-categories"]{Categories}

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
