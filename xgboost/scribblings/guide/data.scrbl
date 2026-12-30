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
                     (only-in polars dataframe series)
                     "../../main.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "data"]{Data}

The fits, @racket[train], @racket[cv], @racket[predict] and @racket[dmatrix] take the same
kinds of data. A @deftech{DMatrix} is
XGBoost's own copy: a matrix of features with labels, weights and the like. @racket[train],
@racket[cv] and @racket[predict] make one from other data, so make it yourself to use it
more than once, or for what only a DMatrix can carry. Racket's garbage collector frees it.

@section[#:tag '("guide-input" "input-kinds")]{Accepted data}

A table of @racketmodname[datasets/core] has names. Each column is a feature, except those
that another argument names. The table @racket['airquality] has the weather and the ozone
of New York on 153 days of 1973 (R Core Team, from the R package @tt{datasets}, under GPL-2
or GPL-3):

@examples[#:eval ev #:label #f
(require datasets/core xgboost)

(define air (load-dataset-table 'airquality))
(dmatrix-feature-names (dmatrix air #:labels "temp"))
]

@racket[#:columns] selects and orders the features:

@examples[#:eval ev #:label #f
(dmatrix-feature-names (dmatrix air #:labels "temp" #:columns '("wind" "solar-r")))
]

Rows are lists or vectors, all of one length:

@examples[#:eval ev #:label #f
(require racket/list)

(define (column name)
  (vector->list (dataset-table-column air name)))
(define rows (map list (column "wind") (column "temp")))
(take rows 3)
(define by-list (dmatrix rows))
(list (dmatrix-rows by-list) (dmatrix-cols by-list))
]

An @racket[f32vector] or @racket[flvector] has the numbers row by row, and needs
@racket[#:ncol]:

@examples[#:eval ev #:label #f
(require ffi/vector)

(define numbers (list->f32vector (map real->double-flonum (flatten rows))))
(define by-number (dmatrix numbers #:ncol 2))
(equal? (dmatrix->list by-number) (dmatrix->list by-list))
]

A Polars @deftech{DataFrame} is read in the same way as a table:

@examples[#:eval ev #:label #f
(require (only-in polars dataframe series))

(define days
  (dataframe (for/list ([name '("wind" "month" "temp")])
               (series (column name) #:name name))))
(define by-frame (dmatrix days #:labels "temp"))
(dmatrix-feature-names by-frame)
(take (dmatrix-label by-frame) 3)
]

@section[#:tag "guide-missing"]{Missing values}

NaN, @racket[dataset-missing] and a Polars null are missing. A tree sends a row whose value
is missing to the side that it learned to be better. The sun was not measured on some of
the days:

@examples[#:eval ev #:label #f
(require racket/function racket/math)

(define sun (dmatrix->list (dmatrix air #:columns '("solar-r"))))
(count (lambda (row) (nan? (first row))) sun)
]

If the data marks a missing value with a number, say so:

@examples[#:eval ev #:label #f
(define coded
  (map (lambda (value) (list (if (dataset-missing? value) -1 value)))
       (column "solar-r")))
(take coded 5)
(take (dmatrix->list (dmatrix coded #:missing -1)) 5)
]

A label cannot be missing, so leave such rows out:

@examples[#:eval ev #:label #f
(eval:error (dmatrix air #:labels "ozone"))

(define ozone (column "ozone"))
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

A split takes one category from the others. With the parameter @tt{max_cat_to_onehot}, a
feature that has at least so many categories is split into two groups of them;
@tt{max_cat_threshold} limits how many are considered. The tree method must be
@racket["hist"], which is the default, or @racket["approx"]. See
@secref["reference-categories"] for the order of the categories, and for data that has codes.

@section[#:tag '("guide-row-values" "ex-dmatrix-metadata")]{Labels, weights and other values}

Values for each row are a sequence, or the name of a column:

@itemlist[
 @item{@racket[#:labels] are the targets, one or several for each row.}
 @item{@racket[#:weights] say how much each row counts.}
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
(define first-days (dmatrix-slice weather '(0 1 2 3)))
(dmatrix-set-label! first-days (take ozone 4))
(dmatrix-set-weight! first-days '(1 1 2 2))

(dmatrix-feature-names first-days)
(dmatrix-label first-days)
(dmatrix-weight first-days)
]

A row with several labels has a list of them. Of a table or DataFrame, name the columns:

@examples[#:eval ev #:label #f
(define two-labels (dmatrix air #:labels '("wind" "temp") #:columns '("month" "day")))
(take (dmatrix-label two-labels) 3)
(dmatrix-set-label! first-days '((7.4 67) (8.0 72) (12.6 74) (11.5 62)))
(dmatrix-label first-days)
]

@section[#:tag '("guide-sparse" "Sparse_and_columnar_inputs" "ex-dmatrix-constructors")]{Sparse and columnar data}

@racket[csr->dmatrix], @racket[csc->dmatrix] and @racket[columns->dmatrix] take data that is
already in such a layout. @racket[csr->dmatrix] takes row offsets, column indices, values
and the number of columns. @racket[csc->dmatrix] takes column offsets, row indices, values
and the number of rows. Here both have the ozone, the sun and the wind of May 4, 5 and 6,
with three missing cells:

@examples[#:eval ev #:label #f
(define by-row
  (csr->dmatrix (u64vector 0 3 4 6)
                (u32vector 0 1 2 2 0 2)
                (f32vector 18.0 313.0 11.5 14.3 28.0 14.9)
                3))
(define by-column
  (csc->dmatrix (u64vector 0 2 3 6)
                (u32vector 0 2 0 0 1 2)
                (f32vector 18.0 28.0 313.0 11.5 14.3 14.9)
                3))
(dmatrix->list by-row)
(equal? (dmatrix->list by-column) (dmatrix->list by-row))
]

@racket[columns->dmatrix] takes one vector for each column:

@examples[#:eval ev #:label #f
(define (column-vector name)
  (list->f32vector (map real->double-flonum (column name))))
(define by-vector
  (columns->dmatrix (list (column-vector "wind") (column-vector "temp"))))
(equal? (dmatrix->list by-vector) (dmatrix->list by-list))
]

@section[#:tag '("guide-files" "Loading_from_a_file")]{Files}

@racket[uri->dmatrix] reads a file in XGBoost's text formats, @racket["libsvm"] and
@racket["csv"]. They are deprecated, and XGBoost says so unless its messages are off. This
file has the ozone, the wind and the temperature of two days:

@examples[#:hidden #:eval ev
(define settings (xgboost-global-config))
(xgboost-set-global-config! "{\"verbosity\": 0}")
]

@examples[#:eval ev #:label #f
(call-with-output-file "days.libsvm"
  (lambda (out)
    (displayln "41 0:7.4 1:67" out)
    (displayln "36 0:8.0 1:72" out)))
(define from-file (uri->dmatrix "days.libsvm" #:format "libsvm"))
(dmatrix->list from-file)
(dmatrix-label from-file)
]

@examples[#:hidden #:eval ev
(xgboost-set-global-config! settings)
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

@section[#:tag "guide-quantile"]{Less memory}

The tree method @racket["hist"] uses the bins, not the values. A @racket[quantile-dmatrix]
keeps nothing else, and takes much less memory. Its number of bins must be that of the
training. Evaluation data takes the bins from the training data, its @racket[#:ref]:

@examples[#:eval ev #:label #f
(define-values (seen new) (split-at (map list (column "wind") (column "month")) 100))
(define-values (seen-temps new-temps) (split-at (column "temp") 100))

(define dseen (quantile-dmatrix seen #:labels seen-temps #:max-bin 16))
(define dnew (quantile-dmatrix new #:labels new-temps #:ref dseen))
(define by-bins
  (train dseen
         #:rounds 3
         #:params '((max-bin . 16))
         #:evals (list (cons "new" dnew))))
]

The model is that of a @racket[dmatrix], and predicts the same from bins and from rows:

@examples[#:eval ev #:label #f
(equal? (predict by-bins dnew) (predict by-bins new))
]

Bins that were made without @racket[#:ref] may have a split of the model inside, which is an
error. A @racket[dmatrix] always works:

@examples[#:eval ev #:label #f
(eval:error (predict by-bins (quantile-dmatrix new #:max-bin 16)))
(equal? (predict by-bins (dmatrix new)) (predict by-bins new))
]

The values are gone. In their place are the lower edges of the bins, and some functions
refuse such a DMatrix:

@examples[#:eval ev #:label #f
(take new 3)
(take (dmatrix->list dnew) 3)
(eval:error (dmatrix-slice dseen '(0 1)))
]

A fit makes such a DMatrix itself, where it can:

@examples[#:eval ev #:label #f
(define fit (xgb-regressor-fit seen seen-temps #:n-estimators 3 #:params '((max-bin . 16))))
(booster-cache (xgb-regressor-result-booster fit))
(equal? (xgb-regressor-predict fit new) (predict by-bins new))
]

@(close-xgboost-eval ev)
