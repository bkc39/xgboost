#lang scribble/manual

@(require "common.rkt")

@(define ev (make-reference-eval))

@title[#:tag "reference-dmatrix"]{DMatrix}

@defproc[(dmatrix? [v any/c]) boolean?]{
Returns @racket[#t] when @racket[v] is a high-level DMatrix value produced by
@racket[dmatrix].
}

@section{Constructors}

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

@section[#:tag "reference-quantile"]{Quantile DMatrix}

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

@section[#:tag "reference-polars"]{Polars Conversions}

@defproc[(series->f32vector [s series?]) f32vector?]{
Reads a numeric Polars series. A null becomes @racket[+nan.0].
}

@defproc[(dataframe-column->f32vector [df dataframe?]
                                      [column (or/c string? exact-nonnegative-integer?)])
         f32vector?]{
Reads one column of @racket[df], by name or position, as
@racket[series->f32vector].
}

@section{Contents}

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

@(close-xgboost-eval ev)
