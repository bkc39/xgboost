#lang scribble/manual

@(require (for-label racket/base
                     racket/contract
                     racket/dict
                     "../../main.rkt"))

@title[#:tag "training"]{Training}

@racket[train] fits a booster to a DMatrix, or to any data that @racket[dmatrix]
accepts, with its @racket[#:labels]. The @racket[#:rounds] keyword sets the number of boosting iterations; the result is
an opaque booster value:

@racketblock[
(require xgboost)

(define dtrain
  (dmatrix rows #:labels labels))

(define model
  (train dtrain
         #:objective "reg:squarederror"
         #:max-depth 3
         #:eta 0.1
         #:verbosity 0
         #:rounds 50))

(train rows #:labels labels #:rounds 50)
]

With a table or DataFrame, name the label column. The evaluation sets can then be
tables or DataFrames too:

@racketblock[
(define priced
  (train houses
         #:labels "price"
         #:evals (list (cons "valid" valid-houses))
         #:rounds 50))

(booster-feature-names priced)  (code:comment "the columns of houses, but \"price\"")
]

The booster keeps these names, in saved models too, and refuses later data whose
names differ: see @secref["prediction"].

The returned booster keeps the training DMatrix (and any @racket[#:evals]
DMatrices) reachable, so their native buffers stay alive for as long as the
booster does.

@section{Saving and loading models}

@racket[save-model] writes the trained tree ensemble to a file; XGBoost picks
the format from the extension (use @filepath{.json} or @filepath{.ubj}).
@racket[load-model] reads it back into a fresh booster:

@racketblock[
(save-model model "model.json")
(define reloaded (load-model "model.json"))
]

To keep the model in memory instead of on disk, serialize to bytes.
@racket[booster->model-bytes] defaults to compact UBJSON; pass
@racket[#:format "json"] for the textual form. @racket[model-bytes->booster]
reverses either:

@racketblock[
(define blob (booster->model-bytes model))           (code:comment "UBJSON")
(define json (booster->model-bytes model #:format "json"))
(define restored (model-bytes->booster blob))
]

A model loaded by any of these routes produces the same predictions as the
original booster.

@margin-note{@racket[save-model] persists only the trained trees. To checkpoint
mid-training and resume per-iteration updates in lockstep, use the full-state
snapshots described in @secref["config"].}

@section[#:tag "early-stopping"]{Scores and early stopping}

With evaluation sets, @racket[train] computes their metrics after each round and
prints them. Give it more rounds than it needs, and
@racket[#:early-stopping-rounds] ends the training when the last metric of the last
set has not improved for that many rounds:

@racketblock[
(define model
  (train dtrain
         #:rounds 1000
         #:evals (list (cons "train" dtrain) (cons "valid" dvalid))
         #:eval-metric '("mae" "rmse")
         #:early-stopping-rounds 20
         #:verbose-eval 50))
]

Here it prints every 50th round and the last; @racket[#:verbose-eval #f] prints
nothing. The metric's name tells whether more is better: AUC, precision, MAP and
NDCG are maximized. Give @racket[#:maximize?] if the name does not tell.

The model keeps the rounds after the best one, and @racket[predict] uses them all
unless told otherwise:

@racketblock[
(booster-best-iteration model)
(booster-best-score model)
(predict model dtest #:iteration-range 'best)
]

@racket[save-model] keeps the best round and its score, for
@racket[load-model] and for Python.

The scores stay on the booster, as association lists by set and metric, or as a
DataFrame with a column for each:

@racketblock[
(~> model booster-eval-history (dict-ref "valid") (dict-ref "rmse"))
(~> model booster-eval-history eval-history->dataframe)
]

@section[#:tag "own-loop"]{Your own loop}

To do something else between rounds, build an untrained booster with
@racket[#:rounds 0] and step it with @racket[booster-update-one-iter!].
@racket[booster-eval-one-iter] returns XGBoost's line of metrics, which
@racket[parse-eval-line] turns into a hash:

@racketblock[
(define evals (list (cons "valid" dvalid)))
(define stepped (train dtrain #:evals evals #:rounds 0))

(for ([round (in-range 30)])
  (booster-update-one-iter! stepped round dtrain)
  (define scores (parse-eval-line (booster-eval-one-iter stepped round evals)))
  (printf "round ~a: ~a\n" round (hash-ref scores "valid-rmse")))
]
