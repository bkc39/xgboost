#lang scribble/manual

@(require (for-label racket/base
                     racket/contract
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

@section[#:tag "early-stopping"]{Early stopping}

XGBoost's Python package offers a built-in early-stopping callback. The Racket
API has no callback mechanism; instead you drive the boosting loop yourself and
decide when to stop. Build an untrained booster with @racket[#:rounds 0] (which
still binds @racket[dtrain] and the @racket[#:evals] DMatrices into its cache),
then step it one round at a time with @racket[booster-update-one-iter!]. After
each round, @racket[booster-eval-one-iter] returns XGBoost's metric line, which
@racket[parse-eval-line] turns into a hash:

@racketblock[
(define model
  (train dtrain
         #:evals (list (cons "eval" deval))
         #:objective "reg:squarederror"
         #:max-depth 3
         #:eta 0.1
         #:verbosity 0
         #:rounds 0))

(define eval-set (list (cons "train" dtrain) (cons "eval" deval)))

(for ([iter (in-range 30)])
  (booster-update-one-iter! model iter dtrain)
  (define metrics (parse-eval-line (booster-eval-one-iter model iter eval-set)))
  (printf "round ~a  eval-rmse ~a\n"
          iter (hash-ref metrics "eval-rmse")))
]

Because you own the loop, early stopping is just ordinary Racket control flow:
track the best metric so far and break out (or stop updating) once it fails to
improve for a chosen number of rounds. The booster after @racket[N] calls to
@racket[booster-update-one-iter!] is exactly an @racket[N]-round model, and
@racket[booster-slice] can later extract the best-iteration prefix if you
trained past it.
