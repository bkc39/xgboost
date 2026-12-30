#lang scribble/manual

@(require scribble/example
          "utils.rkt"
          (for-label (only-in datasets/core dataset-table?)
                     (only-in polars dataframe?)
                     racket/base
                     racket/contract
                     "../main.rkt"))

@(define ev (make-xgboost-eval))
@(ev '(require xgboost))

@title[#:tag "reference-estimators"]{Estimators}

A regressor, a classifier, a ranker and random forests in the manner of scikit-learn: a fit
takes data and targets, and gives a result that predicts. The result holds a booster, for
everything else in this reference.

@section{Fits}

@defproc[(xgb-regressor-fit [X data/c]
                            [y labels/c]
                            [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                            [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                            [#:missing missing real? +nan.0]
                            [#:categorical categorical categorical/c #f]
                            [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                            [#:sample-weight sample-weight row-values/c #f]
                            [#:eval-set eval-set (listof (cons/c data/c labels/c)) '()]
                            [#:sample-weight-eval-set sample-weight-eval-set
                                                      (or/c #f (listof row-values/c))
                                                      #f]
                            [#:eval-metric eval-metric
                                           (or/c #f string? symbol?
                                                 (non-empty-listof (or/c string? symbol?)))
                                           #f]
                            [#:early-stopping-rounds early-stopping-rounds
                                                     (or/c #f exact-positive-integer?)
                                                     #f]
                            [#:verbose-eval verbose-eval (or/c boolean? exact-positive-integer?) #t]
                            [#:n-estimators n-estimators exact-positive-integer? 100]
                            [#:objective objective (or/c string? symbol?) "reg:squarederror"]
                            [#:learning-rate learning-rate (or/c #f (and/c (>=/c 0) rational?)) #f]
                            [#:max-depth max-depth (or/c #f exact-nonnegative-integer?) #f]
                            [#:min-child-weight min-child-weight (or/c #f (>=/c 0)) #f]
                            [#:gamma gamma (or/c #f (>=/c 0)) #f]
                            [#:subsample subsample (or/c #f (real-in 0 1)) #f]
                            [#:colsample-bytree colsample-bytree (or/c #f (real-in 0 1)) #f]
                            [#:colsample-bynode colsample-bynode (or/c #f (real-in 0 1)) #f]
                            [#:reg-alpha reg-alpha (or/c #f (>=/c 0)) #f]
                            [#:reg-lambda reg-lambda (or/c #f (>=/c 0)) #f]
                            [#:tree-method tree-method
                                           (or/c #f "auto" "hist" "approx" "exact"
                                                 'auto 'hist 'approx 'exact)
                                           #f]
                            [#:multi-strategy multi-strategy
                                              (or/c #f "one_output_per_tree" "multi_output_tree"
                                                    'one_output_per_tree 'multi_output_tree)
                                              #f]
                            [#:device device (or/c #f string? symbol?) #f]
                            [#:n-jobs n-jobs (or/c #f -1 exact-nonnegative-integer?) #f]
                            [#:random-state random-state (integer-in 0 2147483647) 0]
                            [#:params params (or/c #f hash? (listof pair?)) #f])
         xgb-regressor-result?]{
Trains a regressor, as Python's @tt{XGBRegressor}. @racket[y] has one number per row, or a
list of them for several targets, or is the name of a column of @racket[X], or a list of such
names. Names such as @racketidfont{data/c} are those of @secref["reference-input"].

@racketblock[
(define fit
  (xgb-regressor-fit houses "price"
                     #:n-estimators 500
                     #:learning-rate 0.1
                     #:eval-set (list (cons other-houses "price"))
                     #:early-stopping-rounds 20))
(xgb-regressor-predict fit new-houses)]

The arguments up to @racket[unseen-category] are those of @racket[train]. A column that
@racket[y] or @racket[sample-weight] names is not a feature.

An evaluation set is a pair of data and its targets, as many for each row as in
@racket[y]. Its scores have the names
@racket["validation_0"], @racket["validation_1"] and so on in
@racket[booster-eval-history]. A table or DataFrame is read by the names of the features,
and may have other columns. The weights of the sets are only those of
@racket[sample-weight-eval-set], one entry for each set. Metrics, output and early stopping
are as for @racket[train]: the last metric of the last set decides.

The fit keeps its data as bins, in a @racket[quantile-dmatrix], which takes much less memory
than a @racket[dmatrix] and gives the same model and scores. It keeps the values as before for:

@itemlist[
 @item{the @racket[tree-method] @racket["exact"] or @racket["approx"], @tt{gblinear}, and a
       @racket[params] with @tt{updater}, @tt{process_type} or @tt{sparse_threshold};}
 @item{data with a value in less than a fifth of its cells, for which bins save little memory;}
 @item{an evaluation set with fewer cells than the training data has edges of bins, which are at
       most about @tt{max_bin} for each feature of numbers;}
 @item{data that bins could score otherwise, such as an evaluation set with a category that the
       training rows do not have. A training row of weight 0 can be such data if it has the largest
       value of a feature: the fit makes the bins first then, and takes longer.}]

On a GPU the CPU makes the bins, so a fit that keeps bins has the model of the CPU, and one that
keeps the values has that of @racket[train] with a @racket[dmatrix].

A hyperparameter that is @racket[#f] has XGBoost's default. @racket[device] is
@racket["cpu"], @racket["cuda"] or @racket["gpu"], the last two also with a number, as
@racket["cuda:0"]. @racket[objective] is any but a ranking one, and but
@racket["multi:softmax"] and @racket["multi:softprob"], which need the number of classes:
@racket[xgb-classifier-fit] trains the second, and @racket[train] both.

@racket[params] has any other parameter of XGBoost, by the name that XGBoost or this
function has for it, with hyphens or underscores. A keyword wins over it, and it wins over
the default of a keyword. A parameter that is there twice is an error, also by two names,
such as @tt{eta} and @tt{learning_rate}. So is another argument of the fit, or of
Python's classes, such as @tt{missing}. Its values are those of @racket[train].

@racket[multi-strategy] is for several outputs: one tree for each, which is the default, or
trees that give all of them. The second needs the @racket[tree-method] @racket["hist"] or
@racket["auto"], and does nothing for @tt{gblinear}. Some objectives take one target only, such
as @racket["reg:quantileerror"], and XGBoost refuses more.

@racketblock[
(xgb-regressor-fit X y #:max-depth 3 #:params '((max_leaves . 8) (grow_policy . "lossguide")))
(xgb-regressor-fit X y
                   #:objective "reg:expectileerror"
                   #:params '((expectile_alpha 0.1 0.5 0.9)))]}

@defproc[(xgb-classifier-fit [X data/c]
                             [y (or/c sequence? string? symbol? dataset-table? dataframe?)]
                             [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                             [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                             [#:missing missing real? +nan.0]
                             [#:categorical categorical categorical/c #f]
                             [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                             [#:sample-weight sample-weight row-values/c #f]
                             [#:eval-set eval-set (listof (cons/c data/c any/c)) '()]
                             [#:sample-weight-eval-set sample-weight-eval-set
                                                       (or/c #f (listof row-values/c))
                                                       #f]
                             [#:eval-metric eval-metric
                                            (or/c #f string? symbol?
                                                  (non-empty-listof (or/c string? symbol?)))
                                            #f]
                             [#:early-stopping-rounds early-stopping-rounds
                                                      (or/c #f exact-positive-integer?)
                                                      #f]
                             [#:verbose-eval verbose-eval (or/c boolean? exact-positive-integer?) #t]
                             [#:n-estimators n-estimators exact-positive-integer? 100]
                             [#:learning-rate learning-rate (or/c #f (and/c (>=/c 0) rational?)) #f]
                             [#:max-depth max-depth (or/c #f exact-nonnegative-integer?) #f]
                             [#:min-child-weight min-child-weight (or/c #f (>=/c 0)) #f]
                             [#:gamma gamma (or/c #f (>=/c 0)) #f]
                             [#:subsample subsample (or/c #f (real-in 0 1)) #f]
                             [#:colsample-bytree colsample-bytree (or/c #f (real-in 0 1)) #f]
                             [#:colsample-bynode colsample-bynode (or/c #f (real-in 0 1)) #f]
                             [#:reg-alpha reg-alpha (or/c #f (>=/c 0)) #f]
                             [#:reg-lambda reg-lambda (or/c #f (>=/c 0)) #f]
                             [#:scale-pos-weight scale-pos-weight (or/c #f (and/c (>=/c 0) rational?)) #f]
                             [#:tree-method tree-method
                                            (or/c #f "auto" "hist" "approx" "exact"
                                                  'auto 'hist 'approx 'exact)
                                            #f]
                             [#:multi-strategy multi-strategy
                                               (or/c #f "one_output_per_tree" "multi_output_tree"
                                                     'one_output_per_tree 'multi_output_tree)
                                               #f]
                             [#:device device (or/c #f string? symbol?) #f]
                             [#:n-jobs n-jobs (or/c #f -1 exact-nonnegative-integer?) #f]
                             [#:random-state random-state (integer-in 0 2147483647) 0]
                             [#:params params (or/c #f hash? (listof pair?)) #f])
         xgb-classifier-result?]{
Trains a classifier, as Python's @tt{XGBClassifier}. @racket[y] is a list, vector or Polars
series with one label per row, or the name of a column of @racket[X]. The labels are exact
integers, strings or symbols, all of one kind; those of a column of text are strings.
For several labels per row, @racket[y] is a list or vector of rows of them, a table or
DataFrame of them, or a list of columns of @racket[X].

@racketblock[
(define fit
  (xgb-classifier-fit X '("yes" "no" "no" "yes") #:max-depth 3))
(xgb-classifier-predict fit X-test)]

There must be at least two classes. Two train @racket["binary:logistic"], and more
@racket["multi:softprob"]; @racket[train] has the other objectives. The labels of an
evaluation set must be among those of @racket[y]. The other arguments are those of
@racket[xgb-regressor-fit]. @racket[scale-pos-weight] is for two classes: the weight of the
second. For three or more XGBoost does not use it.

With several labels per row, each is one of the same two classes, and has a probability of
its own. @racket[scale-pos-weight] is one number for all labels.

@examples[#:eval ev #:label #f
(define X '((0 1) (1 0) (1 1) (0 0)))
(define fit
  (xgb-classifier-fit X '((no yes) (yes no) (yes yes) (no no))
                      #:min-child-weight 0))
(xgb-classifier-predict fit X)
(xgb-classifier-predict-proba fit '((1 0)))
]

A list of text with one entry per row is labels, also if @racket[X] has columns of those
names. For an evaluation set it names columns if @racket[y] is a list of column names, or
has several labels per row.}

@defproc[(xgb-ranker-fit [X data/c]
                         [y row-values/c]
                         [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                         [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                         [#:missing missing real? +nan.0]
                         [#:categorical categorical categorical/c #f]
                         [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                         [#:group group (or/c #f numbers/c) #f]
                         [#:qid qid row-values/c #f]
                         [#:sample-weight sample-weight row-values/c #f]
                         [#:eval-set eval-set (listof (cons/c data/c row-values/c)) '()]
                         [#:eval-group eval-group (or/c #f (listof numbers/c)) #f]
                         [#:eval-qid eval-qid (or/c #f (listof row-values/c)) #f]
                         [#:sample-weight-eval-set sample-weight-eval-set
                                                   (or/c #f (listof row-values/c))
                                                   #f]
                         [#:eval-metric eval-metric
                                        (or/c #f string? symbol?
                                              (non-empty-listof (or/c string? symbol?)))
                                        #f]
                         [#:early-stopping-rounds early-stopping-rounds
                                                  (or/c #f exact-positive-integer?)
                                                  #f]
                         [#:verbose-eval verbose-eval (or/c boolean? exact-positive-integer?) #f]
                         [#:n-estimators n-estimators exact-positive-integer? 100]
                         [#:objective objective
                                      (or/c "rank:ndcg" "rank:map" "rank:pairwise"
                                            'rank:ndcg 'rank:map 'rank:pairwise)
                                      "rank:ndcg"]
                         [#:learning-rate learning-rate (or/c #f (and/c (>=/c 0) rational?)) #f]
                         [#:max-depth max-depth (or/c #f exact-nonnegative-integer?) #f]
                         [#:min-child-weight min-child-weight (or/c #f (>=/c 0)) #f]
                         [#:gamma gamma (or/c #f (>=/c 0)) #f]
                         [#:subsample subsample (or/c #f (real-in 0 1)) #f]
                         [#:colsample-bytree colsample-bytree (or/c #f (real-in 0 1)) #f]
                         [#:colsample-bynode colsample-bynode (or/c #f (real-in 0 1)) #f]
                         [#:reg-alpha reg-alpha (or/c #f (>=/c 0)) #f]
                         [#:reg-lambda reg-lambda (or/c #f (>=/c 0)) #f]
                         [#:tree-method tree-method
                                        (or/c #f "auto" "hist" "approx" "exact"
                                              'auto 'hist 'approx 'exact)
                                        #f]
                         [#:multi-strategy multi-strategy
                                           (or/c #f "one_output_per_tree" "multi_output_tree"
                                                 'one_output_per_tree 'multi_output_tree)
                                           #f]
                         [#:device device (or/c #f string? symbol?) #f]
                         [#:n-jobs n-jobs (or/c #f -1 exact-nonnegative-integer?) #f]
                         [#:random-state random-state (integer-in 0 2147483647) 0]
                         [#:params params (or/c #f hash? (listof pair?)) #f])
         xgb-ranker-result?]{
Trains a ranker, as Python's @tt{XGBRanker}. The rows of a query are together.
@racket[group] has the number of rows of each query, or @racket[qid] the query of each row,
as ids that ascend, integers from 0 to 4294967295; one of them is needed. @racket[qid] may
be the name of a column of @racket[X], which is then not a feature.

@racketblock[
(define fit (xgb-ranker-fit table "grade" #:qid "month"))
(xgb-ranker-predict fit table #:qid "month")]

@racket[y] is the relevance of each row: an integer from 0 to 31 for
@racket["rank:ndcg"], and 0 or 1 for @racket["rank:map"]. @racket[sample-weight] has one
weight per query. A size in @racket[group] may be 0, but not for @racket["rank:map"], with
which XGBoost would end the process.

The queries of the evaluation sets are in @racket[eval-group] or @racket[eval-qid], one
entry for each set, and their weights are one per query too. The scores are not printed,
unless @racket[verbose-eval] asks for it. The other arguments are those of
@racket[xgb-regressor-fit]. A ranker has one output, so both values of
@racket[multi-strategy] give the same model.

@racket[sample-weight] is an error with the @tt{gblinear} booster, unless each query has one
row: XGBoost would read past the end of the weights. Leave them out, or train
@tt{gbtree}. @racket[train] and @racket[cv] refuse the same. XGBoost 3.5 deprecates the
boosters @tt{gblinear} and @tt{dart}, and warns when one is set. A tree booster with
@tt{rate_drop} is what @tt{dart} was.}

@deftogether[(
@defproc[(xgb-rf-regressor-fit [X data/c]
                               [y labels/c]
                               [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                               [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                               [#:missing missing real? +nan.0]
                               [#:categorical categorical categorical/c #f]
                               [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                               [#:sample-weight sample-weight row-values/c #f]
                               [#:eval-set eval-set (listof (cons/c data/c labels/c)) '()]
                               [#:sample-weight-eval-set sample-weight-eval-set
                                                         (or/c #f (listof row-values/c))
                                                         #f]
                               [#:eval-metric eval-metric
                                              (or/c #f string? symbol?
                                                    (non-empty-listof (or/c string? symbol?)))
                                              #f]
                               [#:early-stopping-rounds early-stopping-rounds #f #f]
                               [#:verbose-eval verbose-eval
                                               (or/c boolean? exact-positive-integer?)
                                               #t]
                               [#:n-estimators n-estimators exact-positive-integer? 100]
                               [#:objective objective (or/c string? symbol?) "reg:squarederror"]
                               [#:learning-rate learning-rate (or/c #f (and/c (>=/c 0) rational?)) 1.0]
                               [#:max-depth max-depth (or/c #f exact-nonnegative-integer?) #f]
                               [#:min-child-weight min-child-weight (or/c #f (>=/c 0)) #f]
                               [#:gamma gamma (or/c #f (>=/c 0)) #f]
                               [#:subsample subsample (or/c #f (real-in 0 1)) 0.8]
                               [#:colsample-bytree colsample-bytree (or/c #f (real-in 0 1)) #f]
                               [#:colsample-bynode colsample-bynode (or/c #f (real-in 0 1)) 0.8]
                               [#:reg-alpha reg-alpha (or/c #f (>=/c 0)) #f]
                               [#:reg-lambda reg-lambda (or/c #f (>=/c 0)) 1e-5]
                               [#:tree-method tree-method
                                              (or/c #f "auto" "hist" "approx" "exact"
                                                    'auto 'hist 'approx 'exact)
                                              #f]
                               [#:multi-strategy multi-strategy
                                                 (or/c #f "one_output_per_tree" "multi_output_tree"
                                                       'one_output_per_tree 'multi_output_tree)
                                                 #f]
                               [#:device device (or/c #f string? symbol?) #f]
                               [#:n-jobs n-jobs (or/c #f -1 exact-nonnegative-integer?) #f]
                               [#:random-state random-state (integer-in 0 2147483647) 0]
                               [#:params params (or/c #f hash? (listof pair?)) #f])
         xgb-regressor-result?]
@defproc[(xgb-rf-classifier-fit [X data/c]
                                [y (or/c sequence? string? symbol? dataset-table? dataframe?)]
                                [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                                [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                                [#:missing missing real? +nan.0]
                                [#:categorical categorical categorical/c #f]
                                [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                                [#:sample-weight sample-weight row-values/c #f]
                                [#:eval-set eval-set (listof (cons/c data/c any/c)) '()]
                                [#:sample-weight-eval-set sample-weight-eval-set
                                                          (or/c #f (listof row-values/c))
                                                          #f]
                                [#:eval-metric eval-metric
                                               (or/c #f string? symbol?
                                                     (non-empty-listof (or/c string? symbol?)))
                                               #f]
                                [#:early-stopping-rounds early-stopping-rounds #f #f]
                                [#:verbose-eval verbose-eval
                                                (or/c boolean? exact-positive-integer?)
                                                #t]
                                [#:n-estimators n-estimators exact-positive-integer? 100]
                                [#:learning-rate learning-rate (or/c #f (and/c (>=/c 0) rational?)) 1.0]
                                [#:max-depth max-depth (or/c #f exact-nonnegative-integer?) #f]
                                [#:min-child-weight min-child-weight (or/c #f (>=/c 0)) #f]
                                [#:gamma gamma (or/c #f (>=/c 0)) #f]
                                [#:subsample subsample (or/c #f (real-in 0 1)) 0.8]
                                [#:colsample-bytree colsample-bytree (or/c #f (real-in 0 1)) #f]
                                [#:colsample-bynode colsample-bynode (or/c #f (real-in 0 1)) 0.8]
                                [#:reg-alpha reg-alpha (or/c #f (>=/c 0)) #f]
                                [#:reg-lambda reg-lambda (or/c #f (>=/c 0)) 1e-5]
                                [#:scale-pos-weight scale-pos-weight (or/c #f (and/c (>=/c 0) rational?)) #f]
                                [#:tree-method tree-method
                                               (or/c #f "auto" "hist" "approx" "exact"
                                                     'auto 'hist 'approx 'exact)
                                               #f]
                                [#:multi-strategy multi-strategy
                                                  (or/c #f "one_output_per_tree" "multi_output_tree"
                                                        'one_output_per_tree 'multi_output_tree)
                                                  #f]
                                [#:device device (or/c #f string? symbol?) #f]
                                [#:n-jobs n-jobs (or/c #f -1 exact-nonnegative-integer?) #f]
                                [#:random-state random-state (integer-in 0 2147483647) 0]
                                [#:params params (or/c #f hash? (listof pair?)) #f])
         xgb-classifier-result?])]{
Trains a random forest of @racket[n-estimators] trees in one round, as Python's
@tt{XGBRFRegressor} and @tt{XGBRFClassifier}. Each tree sees 0.8 of the rows, and each
split 0.8 of the features. For several targets or labels, or more than two classes, there are
as many trees for each, unless @racket[multi-strategy] is @racket["multi_output_tree"].

@racketblock[
(define forest (xgb-rf-classifier-fit table "cultivar" #:n-estimators 200))
(xgb-classifier-predict forest table)]

The arguments are those of @racket[xgb-regressor-fit] and @racket[xgb-classifier-fit], and
so are the results. A hyperparameter that is @racket[#f] has XGBoost's default, not that of
the forest. There is one round, so early stopping is an error. XGBoost 3.5 deprecates the
two classes in Python; the same forest is @racket[(num_parallel_tree . 200)] in the
@racket[#:params] of one round of @racket[train].}

@deftogether[(
@defproc[(xgb-regressor-params [#:params params (or/c #f hash? (listof pair?)) #f]
                               [#:<hyperparameter> hyperparameter any/c] ...)
         (and/c hash-eq? immutable?)]
@defproc[(xgb-classifier-params [#:params params (or/c #f hash? (listof pair?)) #f]
                                [#:<hyperparameter> hyperparameter any/c] ...)
         (and/c hash-eq? immutable?)]
@defproc[(xgb-ranker-params [#:params params (or/c #f hash? (listof pair?)) #f]
                            [#:<hyperparameter> hyperparameter any/c] ...)
         (and/c hash-eq? immutable?)]
@defproc[(xgb-rf-regressor-params [#:params params (or/c #f hash? (listof pair?)) #f]
                                  [#:<hyperparameter> hyperparameter any/c] ...)
         (and/c hash-eq? immutable?)]
@defproc[(xgb-rf-classifier-params [#:params params (or/c #f hash? (listof pair?)) #f]
                                   [#:<hyperparameter> hyperparameter any/c] ...)
         (and/c hash-eq? immutable?)])]{
The hyperparameters of a fit with these arguments, by name. The keywords are those of the
fit from @racket[#:n-estimators] on. The hash is for the @racket[#:params] of the fits, not
for that of @racket[train] and @racket[cv], which refuse it: XGBoost has no @racket[#f] for a
default, and takes the number of rounds or trees elsewhere. It has every hyperparameter, so
a fit of another kind would not use its own defaults.

@racketblock[
(define params (xgb-regressor-params #:learning-rate 0.1 #:max-depth 3))
(hash-ref params 'learning-rate)
(xgb-regressor-fit X y #:params params #:max-depth 4)]}

@section{Predictions}

@defproc[(xgb-regressor-predict [result xgb-regressor-result?]
                                [X data/c]
                                [#:unseen-category unseen-category (or/c 'error 'missing) 'error])
         list?]{
Predicts for each row of @racket[X]: a flonum, or a list of them if there are several targets
or the objective gives several numbers. If training stopped early, only the rounds up to the
best one are used.

A table or DataFrame is read by the names of the model's features, in any order, and may
have other columns. A flat vector needs no @racket[#:ncol]. What was missing for the fit is
missing here.}

@defproc[(xgb-classifier-predict [result xgb-classifier-result?]
                                 [X data/c]
                                 [#:unseen-category unseen-category (or/c 'error 'missing) 'error])
         (listof (or/c exact-integer? string? symbol?
                       (listof (or/c exact-integer? string? symbol?))))]{
The label of the most probable class of each row, or of the first of equally probable ones.
With several labels per row, a list of them for each row: the second class where its
probability is over 0.5.
@racket[X] is as for @racket[xgb-regressor-predict].}

@defproc[(xgb-classifier-predict-proba [result xgb-classifier-result?]
                                       [X data/c]
                                       [#:unseen-category unseen-category (or/c 'error 'missing)
                                                          'error])
         (listof (listof flonum?))]{
The probability of each class for each row, in the order of
@racket[xgb-classifier-result-classes]. With several labels per row, a list for each row with
the probability of the second class for each label. Margins, contributions and leaves are
given by @racket[predict] of the booster.}

@defproc[(xgb-ranker-predict [result xgb-ranker-result?]
                             [X data/c]
                             [#:group group (or/c #f numbers/c) #f]
                             [#:qid qid row-values/c #f]
                             [#:unseen-category unseen-category (or/c 'error 'missing) 'error])
         list?]{
A score for each row; a higher one ranks first in its query. With @racket[group] or
@racket[qid], a list of scores for each query. @racket[X] is as for
@racket[xgb-regressor-predict].}

@section{Results}

@deftogether[(
@defproc[(xgb-regressor-result? [v any/c]) boolean?]
@defproc[(xgb-classifier-result? [v any/c]) boolean?]
@defproc[(xgb-ranker-result? [v any/c]) boolean?])]{
Whether @racket[v] is a fit.}

@deftogether[(
@defproc[(xgb-regressor-result-booster [result xgb-regressor-result?]) booster?]
@defproc[(xgb-classifier-result-booster [result xgb-classifier-result?]) booster?]
@defproc[(xgb-ranker-result-booster [result xgb-ranker-result?]) booster?])]{
The trained model itself. @racket[booster-best-iteration], @racket[booster-eval-history] and
@racket[booster-categories], for example, read what it knows.}

@defproc[(xgb-classifier-result-classes [result xgb-classifier-result?])
         (listof (or/c exact-integer? string? symbol?))]{
The labels, sorted, each once.}

@deftogether[(
@defproc[(xgb-regressor-result-n-features-in [result xgb-regressor-result?])
         exact-positive-integer?]
@defproc[(xgb-classifier-result-n-features-in [result xgb-classifier-result?])
         exact-positive-integer?]
@defproc[(xgb-ranker-result-n-features-in [result xgb-ranker-result?])
         exact-positive-integer?])]{
The number of features.}

@deftogether[(
@defproc[(xgb-regressor-result-feature-importances [result xgb-regressor-result?])
         (listof (or/c flonum? (listof flonum?)))]
@defproc[(xgb-classifier-result-feature-importances [result xgb-classifier-result?])
         (listof (or/c flonum? (listof flonum?)))]
@defproc[(xgb-ranker-result-feature-importances [result xgb-ranker-result?])
         (listof (or/c flonum? (listof flonum?)))])]{
The mean gain of the splits on each feature, divided by the sum of these means, in the order
of the features, as Python's @tt{feature_importances_}. For a @tt{gblinear} model it is the
share in the weights, with a list for each feature if there are several outputs: targets,
labels, or more than two classes. Their weights may have a sum near 0, by which they are
divided: the shares then mean little, and differ from Python's.
@racket[booster-feature-score] has other kinds of importance.}

@section[#:tag "reference-estimators-save"]{Save and Load}

A result is saved as its booster. The classes and the missing marker are in the model's
attribute @racket["xgboost-rkt:estimator"], which @racket[booster-set-attr!] does not set.
A slice of the model has it too, and so has a model that @racket[train] continues.

@racketblock[
(save-model (xgb-classifier-result-booster fit) "iris.ubj")
(define loaded (booster->xgb-classifier-result (load-model "iris.ubj")))]

Python loads the file too, and predicts the same. Its classes are the integers from 0, and
it needs @tt{missing=} again.

To go on from a model with an attribute, @racket[train] needs data with the same
@racket[#:missing], and labels that are the numbers of the classes, from 0. For a ranker it
needs a DMatrix with the queries; raw data has none, and is an error:

@racketblock[
(train (dmatrix X #:labels y #:group sizes)
       #:from (xgb-ranker-result-booster ranker))]

What was missing for a DMatrix is not known: there the attribute stays, and is wrong if the
DMatrix had another marker. Nor does Python change the attribute: after
@racketidfont{set_attr(**other.attributes())} the model has the classes and the marker of
the other, and after more training there it keeps its own. Remove an attribute that is
wrong; the classes are then the integers from 0, and NaN is missing:

@racketblock[
(booster-delete-attr! model "xgboost-rkt:estimator")]

@defproc[(booster->xgb-classifier-result [b booster?]) xgb-classifier-result?]{
The fit whose booster @racket[b] was. A model from @racket[train] or Python is a classifier
if its objective is @racket["binary:logistic"], with one or several labels per row, or
@racket["multi:softprob"]; its classes are the integers from 0, and only NaN is missing.}

@defproc[(booster->xgb-regressor-result [b booster?]) xgb-regressor-result?]{
The fit whose booster @racket[b] was. A model from @racket[train] or Python is a regressor
unless its objective is a ranking one or a fit made it a classifier; only NaN is missing.}

@defproc[(booster->xgb-ranker-result [b booster?]) xgb-ranker-result?]{
The fit whose booster @racket[b] was. A model from @racket[train] or Python is a ranker if
its objective is a ranking one; only NaN is missing.}

@section{Differences from Python}

@tabular[#:style 'boxed #:column-properties '(left left) #:row-properties '(bottom-border ())
 (list
  (list @bold{Racket} @bold{Python 3.5.0})
  (list "Labels are any integers, strings or symbols." "Labels are 0 to K-1.")
  (list "Labels that are floats or booleans are an error." "They are read as integers.")
  (list "An evaluation label that is not in the training data is an error."
        "For two classes it is scored.")
  (list "The objective of a classifier follows from its classes." "It may be any.")
  (list "A regressor has no ranking objective." "It may have one.")
  (list @elem{A regressor cannot train @racket["multi:softmax"] or
              @racket["multi:softprob"].}
        @elem{It can, with @tt{num_class}.})
  (list @elem{@racket[#:params] may have @tt{eta} for @racket[#:learning-rate], and other
              names of XGBoost; a parameter that is there twice is an error.}
        "One of two names is ignored.")
  (list @elem{@racket[#:n-estimators] is at least 1.} "It may be 0.")
  (list @elem{@racket[#:random-state] is from 0 to 2147483647, and is 0 by default.}
        @elem{Any integer, or @tt{None}, which is 0.})
  (list "A table that is predicted may have more columns, in any order."
        "It has the same columns, in the same order.")
  (list "The missing marker is saved with the model." "It is not.")
  (list @elem{@racket[#:missing], @racket[#:eval-metric] and
              @racket[#:early-stopping-rounds] are arguments of the fit.}
        "They are arguments of the class.")
  (list @elem{@racket[#:missing] is for the columns of numbers only.}
        @elem{A category is missing too if its code is equal to @tt{missing}.})
  (list @elem{A model without a split has importances of 0, and so has a @tt{gblinear}
              model whose weights sum to 0. Where the sum is near 0, it is that of
              double precision.}
        @elem{The second has its weights, undivided. The sum is that of single
              precision, so the shares differ.})
  (list "The two classes of several labels may be any two." "They are 0 and 1.")
  (list "With several labels, two classes are needed."
        "A label matrix that is all zeros still trains, with probabilities of the wrong shape.")
  (list "A flat vector of labels has one for each row."
        "Its length may be a multiple of the rows.")
  (list @elem{@racket[train] has callbacks, other models to go on from, and objectives
              and metrics that are procedures; @racket[dmatrix] has base margins.
              @racket[booster->xgb-regressor-result] makes a fit of such a model.}
        @elem{They are arguments of the class or of @tt{fit}.})
  (list @elem{The @racket[#:qid] of a ranker may be any column.}
        @elem{It may be only a column with the name @tt{qid}.})
  (list "A query id is an integer from 0 to 4294967295."
        "It may be a float, a negative or a larger number.")
  (list "A ranker may give its scores by query." "It gives them by row.")
  (list @elem{A query without rows is an error for @racket["rank:map"].}
        "It ends the process.")
  (list @elem{Query weights are an error for @tt{gblinear}.}
        "Its scores differ from run to run.")
  (list @elem{@racket[#:params] may have @tt{eta} or @tt{lambda} for a forest.}
        "The default of the forest wins over them.")
  (list @elem{@tt{num_parallel_tree} is an error for a forest: @racket[#:n-estimators] is the
              number of trees.}
        @elem{@tt{n_estimators} replaces it.})
  (list "A forest refuses early stopping at the fit." "The constructor refuses it.")
  (list "There is no score."
        @elem{@tt{score} is the accuracy or R@superscript{2}, or the last metric of a
              ranker.}))]

@(close-xgboost-eval ev)
