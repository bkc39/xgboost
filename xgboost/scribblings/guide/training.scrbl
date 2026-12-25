#lang scribble/manual

@(require (for-label ffi/vector
                     racket/base
                     racket/contract
                     racket/dict
                     racket/list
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

@margin-note{@racket[save-model] persists only the trained trees. The full-state
snapshots described in @secref["config"] have the parameters too.}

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

@section[#:tag "cross-validation"]{Cross-validation}

@racket[cv] holds out each row once, instead of the same rows always. It trains a
booster for each fold and gives the mean and the standard deviation of their scores:

@racketblock[
(define r
  (cv houses #:labels "price" #:folds 5 #:rounds 200 #:early-stopping-rounds 20))
(cv-result->dataframe r)
]

The boosters of the folds are dropped. Train the model on all rows, for the number of
rounds that was best; rounds count from 0:

@racketblock[
(train houses #:labels "price" #:rounds (add1 (cv-result-best-iteration r)))
]

The same @racket[#:random-state] gives the same folds, so parameters can be compared:

@racketblock[
(define by-depth
  (for/list ([depth (in-list '(1 2 6))])
    (cons depth
          (cv-result-best-score
           (cv houses #:labels "price" #:max-depth depth #:rounds 200
               #:early-stopping-rounds 20)))))
(argmin cdr by-depth)
]

Use @racket[#:stratified? #t] for classes of which some are rare. Rows that belong
together, or follow each other in time, need folds of your own. Give the rows to test in
each fold, or a pair of the rows to train on and those to test. For rows in the order of
time, train on the earlier ones:

@racketblock[
(cv dtrain #:folds (list (range 0 20) (range 20 40)))
(cv dtrain
    #:folds (list (cons (range 0 20) (range 20 30))
                  (cons (range 0 30) (range 30 40))))
]

See @secref["ex-cross-validation"] for a complete program.

@section[#:tag "metric-functions"]{Your own metric}

A @racket[#:metric-fn] scores the predictions for each evaluation set after each
round. It returns a name and a number, which is printed, recorded and used by early
stopping as XGBoost's scores are:

@racketblock[
(define (accuracy predictions dm)
  (define right
    (for/sum ([p (in-list (f32vector->list predictions))]
              [label (in-list (dmatrix-label dm))])
      (if (= label (if (> p 0.5) 1 0)) 1 0)))
  (cons "accuracy" (/ right (dmatrix-rows dm))))

(train dtrain
       #:objective "binary:logistic"
       #:rounds 1000
       #:evals (list (cons "valid" dvalid))
       #:metric-fn accuracy
       #:early-stopping-rounds 20
       #:maximize? #t)
]

Without @racket[#:maximize?], this would stop at the lowest accuracy.

@section[#:tag "callbacks"]{Callbacks}

A callback is called around the training and each round. This one stops when the score
is good enough:

@racketblock[
(define good-enough
  (training-callback
   #:after-iteration
   (lambda (model round scores)
     (~> scores (dict-ref "valid") (dict-ref "rmse") (< 0.1)))))

(train dtrain
       #:rounds 1000
       #:evals (list (cons "valid" dvalid))
       #:callbacks (list good-enough))
]

It gets the scores of one round. @racket[(booster-eval-history model)] has those of
the rounds so far.

Three come with the package. @racket[early-stopping] does what
@racket[#:early-stopping-rounds] does, by a metric that you choose, and can return the
model of the best round. @racket[learning-rate-scheduler] changes the learning rate.
@racket[training-checkpoint] saves the model every so many rounds:

@racketblock[
(train dtrain
       #:rounds 1000
       #:evals (list (cons "train" dtrain) (cons "valid" dvalid))
       #:eval-metric '("mae" "rmse")
       #:callbacks
       (list (early-stopping #:rounds 20 #:metric-name "mae" #:save-best? #t)
             (learning-rate-scheduler (lambda (round) (* 0.3 (expt 0.99 round))))
             (training-checkpoint "checkpoints" #:interval 50)))
]

@section[#:tag "continuing"]{Continuing}

@racket[#:from] adds rounds to a model, or to the file or bytes of one, which stays as
it is:

@racketblock[
(define longer
  (train dtrain #:rounds 50 #:from model))
(train dtrain #:rounds 50 #:from "model.ubj" #:max-depth 3 #:eta 0.1)
]

A booster brings its parameters along. A file does not have them, so give them again.
Only the @tt{booster} cannot change: the trees of a @tt{gbtree} model are not those of a
@tt{dart} model.

@section[#:tag "own-loop"]{Your own loop}

For full control, build an untrained booster with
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
