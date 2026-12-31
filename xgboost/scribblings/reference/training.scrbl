#lang scribble/manual

@(require "common.rkt")

@(define ev (make-reference-eval))

@title[#:tag '("reference-training" "Training")]{Training}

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
(define two (dmatrix '((1 2) (3 4)) #:labels '((0 1) (1 0))))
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

@section[#:tag "reference-scores"]{Scores by Round}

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

@section[#:tag "reference-rounds"]{Single Rounds}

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

@(close-xgboost-eval ev)
