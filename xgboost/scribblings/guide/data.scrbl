#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     ffi/vector
                     racket/base
                     (only-in racket/flonum flvector)
                     racket/function
                     racket/list
                     racket/math
                     (only-in polars dataframe polars-null series)
                     "../../main.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "data"]{Data}

The fits, @racket[train], @racket[cv], @racket[predict] and @racket[dmatrix] take the same
kinds of data. A @deftech{DMatrix} is
XGBoost's own copy: a matrix of features with labels, weights and the like. @racket[train],
@racket[cv] and @racket[predict] make one from other data, so make it yourself to use it
more than once, or for what only a DMatrix can carry. Racket's garbage collector frees it.

@section[#:tag '("guide-input" "input-kinds")]{Accepted data}

Rows are lists or vectors, all of one length:

@examples[#:eval ev #:label #f
(require xgboost)

(define three-rows
  (dmatrix '((1.0 2.0 0.5)
             (2.0 1.0 1.5)
             (3.0 0.5 0.0))))
(dmatrix-rows three-rows)
(dmatrix-cols three-rows)
]

An @racket[f32vector] or @racket[flvector] has the numbers row by row, and needs
@racket[#:ncol]:

@examples[#:eval ev #:label #f
(require ffi/vector)

(dmatrix->list (dmatrix (f32vector 1.0 2.0 3.0
                                   4.0 5.0 6.0)
                        #:ncol 3))
]

A table of @racketmodname[datasets/core] has names. Each column is a feature, except those
that another argument names. The table @racket['airquality] has the weather and the ozone
of New York on 153 days of 1973 (R Core Team, from the R package @tt{datasets}, under GPL-2
or GPL-3):

@examples[#:eval ev #:label #f
(require datasets/core)

(define air (load-dataset-table 'airquality))
(dmatrix-feature-names (dmatrix air #:labels "temp"))
]

@racket[#:columns] selects and orders the features:

@examples[#:eval ev #:label #f
(dmatrix-feature-names (dmatrix air #:labels "temp" #:columns '("wind" "solar-r")))
]

A Polars @deftech{DataFrame} is read in the same way:

@examples[#:eval ev #:label #f
(require (only-in polars dataframe polars-null series))

(define houses
  (dataframe (list (series '(50.0 80.0 120.0) #:name "area")
                   (series (list 1970 polars-null 2004) #:name "built")
                   (series '(210.0 300.0 520.0) #:name "price"))))
(define priced (dmatrix houses #:labels "price"))
(dmatrix->list priced)
(dmatrix-label priced)
]

@section[#:tag "guide-missing"]{Missing values}

NaN, @racket[dataset-missing] and a Polars null are missing. A tree sends a row whose value
is missing to the side that it learned to be better. The sun was not measured on some of
the days:

@examples[#:eval ev #:label #f
(require racket/function racket/list racket/math)

(define sun (dmatrix->list (dmatrix air #:columns '("solar-r"))))
(count (lambda (row) (nan? (first row))) sun)
]

If the data marks a missing value with a number, say so:

@examples[#:eval ev #:label #f
(dmatrix->list (dmatrix '((1.0 2.0) (-1.0 4.0)) #:missing -1.0))
]

A label cannot be missing, so leave such rows out:

@examples[#:eval ev #:label #f
(eval:error (dmatrix air #:labels "ozone"))

(define ozone (vector->list (dataset-table-column air "ozone")))
(define measured (indexes-where ozone (negate dataset-missing?)))
(define weather (dmatrix air #:columns '("solar-r" "wind" "temp" "month")))
(define dtrain (dmatrix-slice weather measured))
(dmatrix-set-label! dtrain (filter (negate dataset-missing?) ozone))
(dmatrix-rows dtrain)
]

@section[#:tag '("guide-categories" "Categorical_splits")]{Categorical columns}

Text is an error, unless @racket[#:categorical] asks for it. The table @racket['titanic]
counts the people on the ship by class, sex, age and whether they @tt{survived} (R Core
Team, as above). Each row stands for @tt{frequency} people:

@examples[#:eval ev #:label #f
(define titanic (load-dataset-table 'titanic))
(dataset-table-names titanic)

(define survival
  (xgb-classifier-fit titanic "survived"
                      #:categorical #t
                      #:sample-weight "frequency"
                      #:max-depth 3))
(booster-categories (xgb-classifier-result-booster survival))
]

@racket[#t] takes all columns of text. A list of names takes those columns, which may also
have integers, such as postal codes. @racket[dmatrix], @racket[train] and @racket[cv] have
the same keyword.

The model keeps the categories, and reads other tables by them. A category that it does not
have is an error, or a missing value if you say so:

@examples[#:eval ev #:label #f
(define guest
  (dataset-table '("class" "sex" "age") '(("Guest") ("Female") ("Adult"))))
(eval:error (xgb-classifier-predict survival guest))
(xgb-classifier-predict survival guest #:unseen-category 'missing)
]

The parameters @tt{max_cat_to_onehot} and @tt{max_cat_threshold} say how a split divides the
categories. The tree method must be @racket["hist"], which is the default, or
@racket["approx"]. See @secref["reference-categories"] for the order of the categories,
and for data that has codes.

@section[#:tag '("guide-row-values" "ex-dmatrix-metadata")]{Labels, weights and other values}

Values for each row are a sequence, or the name of a column:

@itemlist[
 @item{@racket[#:labels] and @racket[#:weights] are the target and the importance of each
  row.}
 @item{@racket[#:base-margin] is the raw score to start from, such as the
  @racket['margin] prediction of another model.}
 @item{@racket[#:group] or @racket[#:qid] says which rows belong to a query: see
  @secref["ranking"].}
 @item{@racket[#:label-lower-bound] and @racket[#:label-upper-bound] are the interval of a
  survival time: see @secref["ex-aft-survival"].}
 @item{@racket[#:feature-names], @racket[#:feature-types] and @racket[#:feature-weights]
  have one entry for each feature.}]

All but @racket[#:qid] and @racket[#:feature-weights] have a setter for a DMatrix that
exists, and most have a getter:

@examples[#:eval ev #:label #f
(define people
  (dmatrix '((1.71 64.0) (1.80 81.0)) #:feature-names '("height" "weight")))
(dmatrix-set-label! people '(0 1))
(dmatrix-set-weight! people '(1 2))

(dmatrix-feature-names people)
(dmatrix-label people)
(dmatrix-weight people)
]

@section[#:tag '("guide-sparse" "Sparse_and_columnar_inputs" "ex-dmatrix-constructors")]{Sparse and columnar data}

@racket[csr->dmatrix], @racket[csc->dmatrix] and @racket[columns->dmatrix] take data that is
already in such a layout. @racket[csr->dmatrix] takes row offsets, column indices, values
and the number of columns. @racket[csc->dmatrix] takes column offsets, row indices, values
and the number of rows. Here both make the same matrix, with two missing cells:

@examples[#:eval ev #:label #f
(define by-row
  (csr->dmatrix (u64vector 0 2 4)
                (u32vector 0 2 1 2)
                (f32vector 1.0 3.0 5.0 6.0)
                3))
(define by-column
  (csc->dmatrix (u64vector 0 1 2 4)
                (u32vector 0 1 0 1)
                (f32vector 1.0 5.0 3.0 6.0)
                2))
(dmatrix->list by-row)
(equal? (dmatrix->list by-column) (dmatrix->list by-row))
]

@racket[columns->dmatrix] takes one vector for each column:

@examples[#:eval ev #:label #f
(dmatrix->list (columns->dmatrix (list (f32vector 1.0 4.0)
                                       (f32vector 2.0 5.0)
                                       (f32vector 3.0 6.0))))
]

@section[#:tag '("guide-files" "Loading_from_a_file")]{Files}

@racket[uri->dmatrix] reads a file in XGBoost's text formats, @racket["libsvm"] and
@racket["csv"]:

@examples[#:eval ev #:label #f
(call-with-output-file "days.libsvm"
  (lambda (out)
    (displayln "1 0:7.4 1:67" out)
    (displayln "0 0:8.0 1:72" out)))
(define days (uri->dmatrix "days.libsvm" #:format "libsvm"))
(dmatrix->list days)
(dmatrix-label days)
]

@racket[dmatrix-save-binary!] writes a DMatrix with its labels in XGBoost's binary format,
which @racket[uri->dmatrix] reads too:

@examples[#:eval ev #:label #f
(dmatrix-save-binary! dtrain "ozone.dmatrix")
(dmatrix-rows (uri->dmatrix "ozone.dmatrix"))
]

@section[#:tag '("guide-contents"
                 "Inspecting_a_DMatrix"
                 "ex-print-dmatrix"
                 "ex-dmatrix-slicing-binary"
                 "ex-quantile-cuts")]{Rows and contents}

@racket[dmatrix-slice] copies rows into a new DMatrix, with their labels and weights. Here
every fourth day is kept for a test:

@examples[#:eval ev #:label #f
(define-values (test-days training-days)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dmatrix-rows dtrain))))
(define dtest (dmatrix-slice dtrain test-days))
(define dfit (dmatrix-slice dtrain training-days))
(map dmatrix-rows (list dtest dfit))
]

@racket[dmatrix->list] gives all rows as lists, and @racket[dmatrix-show] prints them:

@examples[#:eval ev #:label #f
(dmatrix-show (dmatrix-slice dtrain '(0 1 2)))
]

After a training with the tree method @racket["hist"], a DMatrix has the cuts by which the
values of each feature were put into bins. The first result has the place where the cuts of
each feature begin in the second:

@examples[#:eval ev #:label #f
(void (train dfit #:params '((max-bin . 4))))
(dmatrix-quantile-cut dfit)
]

@(close-xgboost-eval ev)
