#lang scribble/manual

@(require (for-label (only-in datasets/core dataset-missing load-dataset-table)
                     ffi/vector
                     racket/base
                     racket/contract
                     (only-in racket/flonum flvector)
                     (only-in polars dataframe?)
                     "../../main.rkt"))

@title[#:tag "data"]{Data Interface}

XGBoost trains and predicts over a @deftech{DMatrix}: a dense or sparse feature
matrix together with optional per-row metadata such as labels and weights. In
the high-level API a DMatrix is an opaque Racket value whose native handle is
reclaimed by the garbage collector; you never free it by hand.

@section[#:tag "guide-input"]{Building a DMatrix}

@racket[dmatrix] accepts rows, a @racketmodname[datasets/core] table, a Polars
@deftech{DataFrame}, or row-major numbers with @racket[#:ncol]:

@racketblock[
(require ffi/vector
         xgboost
         (only-in datasets/core load-dataset-table)
         (only-in polars read-csv))

(dmatrix '((1.0 2.0 0.5)
           (2.0 1.0 1.5)
           (3.0 0.5 0.0)))

(dmatrix (f32vector 1.0 2.0 3.0
                    4.0 5.0 6.0)
         #:ncol 3)

(dmatrix (load-dataset-table 'mtcars) #:labels "mpg" #:columns '("wt" "hp"))

(dmatrix (read-csv "houses.csv") #:labels "price")
]

Every column of a table or DataFrame is a feature, except those that another
argument names. @racket[#:columns] selects and orders the features. They must be
numeric, or categorical, as @secref["guide-categories"] shows; the names of the columns
become feature names.

NaN, @racket[dataset-missing] and a Polars null are missing. If your data marks
missing values with a number, say so:

@racketblock[
(dmatrix '((1.0 2.0) (-1.0 4.0)) #:missing -1.0)
]

@racket[train] and @racket[predict] accept the same data without a DMatrix. For an
end-to-end model from a DataFrame, see the @secref["ex-iris-polars"] example.

@section[#:tag "guide-categories"]{Categorical columns}

@racket[#:categorical #t] makes each column of text a categorical feature: strings of a
table, or a Polars String, Categorical or Enum column. A list names the columns
instead, which can also have integers, such as postal codes:

@racketblock[
(train houses #:labels "price" #:categorical #t)
(train houses #:labels "price" #:categorical '("city" "zip"))
]

@racket[cv] takes the same keyword.

The model keeps the categories, and reads later tables by them.
@racket[booster-categories] returns them: the name of each categorical column, with its
categories.

@racketblock[
(define priced (train houses #:labels "price" #:categorical #t))
(predict priced new-houses)
(predict priced new-houses #:unseen-category 'missing)
]

A city that the model has not seen is an error in the first prediction, and a missing
value in the second. See the @secref["ex-categorical"] example, and
@secref["reference-categories"] for the order of the categories and for codes that you
give yourself.

@section[#:tag "guide-row-values"]{Labels and other values per row}

Labels, weights and the like are sequences with one entry per row, or names of
columns:

@racketblock[
(dmatrix '((1.0 2.0) (3.0 4.0)) #:labels '(0 1) #:weights '(1 2))

(dmatrix houses #:labels "price" #:weights "area")
]

@itemlist[
 @item{@racket[#:labels] and @racket[#:weights] are the target and importance of
  each row.}
 @item{@racket[#:base-margin] is the raw score to start from, such as the
  @racket['margin] prediction of another model.}
 @item{@racket[#:group] or @racket[#:qid] says which rows belong to a query: see
  @secref["ranking"].}
 @item{@racket[#:label-lower-bound] and @racket[#:label-upper-bound] are the
  interval of a survival time: see the @secref["ex-aft-survival"] example.}
 @item{@racket[#:feature-names], @racket[#:feature-types] and
  @racket[#:feature-weights] have one entry per feature.}]

Each has a setter, such as @racket[dmatrix-set-label!], for a DMatrix that exists,
and most have a getter:

@racketblock[
(define dm (dmatrix '((1.0 2.0) (3.0 4.0)) #:feature-names '("height" "weight")))
(dmatrix-set-label! dm '(0.25 0.75))

(dmatrix-feature-names dm)  (code:comment "=> '(\"height\" \"weight\")")
(dmatrix-label dm)          (code:comment "=> '(0.25 0.75)")
]

@section{Sparse and columnar inputs}

@racket[csr->dmatrix], @racket[csc->dmatrix] and @racket[columns->dmatrix] take
data that is already in such a layout, with the keywords above. The first two
matrices are the same, with two missing cells:

@racketblock[
(code:comment "row offsets, column indices, values, number of columns")
(csr->dmatrix (u64vector 0 2 4)
              (u32vector 0 2 1 2)
              (f32vector 1.0 3.0 5.0 6.0)
              3
              #:labels '(0 1))

(code:comment "column offsets, row indices, values, number of rows")
(csc->dmatrix (u64vector 0 1 2 4)
              (u32vector 0 1 0 1)
              (f32vector 1.0 5.0 3.0 6.0)
              2)

(code:comment "one f32vector per column")
(columns->dmatrix (list (f32vector 1.0 4.0)
                        (f32vector 2.0 5.0)
                        (f32vector 3.0 6.0)))
]

@section{Loading from a file}

@racket[uri->dmatrix] reads an XGBoost-supported file or URI. Pass
@racket[#:format] to disambiguate when the extension is not enough:

@racketblock[
(uri->dmatrix "train.libsvm" #:format "libsvm")
]

A DMatrix can also be written to XGBoost's binary buffer format with
@racket[dmatrix-save-binary!] and reloaded later with
@racket[uri->dmatrix].

@section{Inspecting a DMatrix}

@racket[dmatrix-rows] and @racket[dmatrix-cols] report the shape,
@racket[dmatrix->list] materializes the contents as nested lists (missing cells
appear as @racket[+nan.0]), and @racket[dmatrix-show] prints a human-readable
rendering.
