#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-cv"]{Cross-Validation}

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
