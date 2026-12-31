#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     ffi/vector
                     racket/base
                     racket/dict
                     racket/function
                     racket/list
                     threading
                     "../../main.rkt"
                     "../../plot.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "training"]{Training}

@racket[train] trains a booster on a @tech{DMatrix}, or on any data that @racket[dmatrix]
takes, with its @racket[#:labels]. This chapter predicts the
@tt{response} of the @racket['diabetes] table, which @secref["choosing"] describes. Every
fifth patient is kept to test the model, and every fifth to follow the training:

@examples[#:eval ev #:label #f
(require datasets/core
         ffi/vector
         racket/dict
         racket/function
         racket/list
         threading
         xgboost)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define (part . places)
  (dmatrix-slice patients
                 (filter (lambda (row) (memv (modulo row 5) places))
                         (range (dmatrix-rows patients)))))
(define dtest (part 0))
(define dvalid (part 1))
(define dtrain (part 2 3 4))

(define model
  (train dtrain #:rounds 50 #:max-depth 3 #:eta 0.1))
]

@section[#:tag '("early-stopping" "Evaluation_sets")]{Scores and early stopping}

@racket[#:evals] names the data to score after each round, and @racket[#:eval-metric] the
metrics. A set is a DMatrix with labels. If the training data is a table or DataFrame, and
@racket[#:labels] names its column, a set can be one too.

Training on for too long makes a model worse on new data.
@racket[#:early-stopping-rounds] ends it when the last metric of the last set has not
improved for that many rounds:

@examples[#:eval ev #:label #f
(define stopped
  (train dtrain
         #:rounds 1000
         #:max-depth 3
         #:eta 0.1
         #:evals (list (cons "train" dtrain) (cons "valid" dvalid))
         #:eval-metric '("mae" "rmse")
         #:early-stopping-rounds 20
         #:verbose-eval 20))
]

@racket[#:verbose-eval 20] prints every 20th round and the last. Without it every round is
printed, and with @racket[#f] none. The name of a metric tells whether more is better, as
it is for AUC, precision, MAP and NDCG; if not, give @racket[#:maximize?].

The model keeps the rounds after the best one, and @racket[predict] uses them all unless
told otherwise:

@examples[#:eval ev #:label #f
(booster-boosted-rounds stopped)
(booster-best-iteration stopped)
(booster-best-score stopped)
(take (predict stopped dtest #:iteration-range 'best) 3)
]

@racket[booster-eval-history] has the scores of all rounds, by set and metric:

@examples[#:eval ev #:label #f
(~> stopped booster-eval-history (dict-ref "valid") (dict-ref "rmse") (take 3))
]

@racket[eval-history->dataframe] makes a Polars @tech{DataFrame} of them, with a column such
as @racket["valid-rmse"] for each metric of each set. @racket[plot-eval-history], of
@racketmodname[xgboost/plot], draws them, with a dotted line at the best round:

@examples[#:eval ev #:label #f
(require xgboost/plot)
(plot-eval-history stopped #:metric "rmse")
]

The scores of the training rows keep falling, and those of the others do not.

@section[#:tag "cross-validation"]{Cross-validation}

On little data, one set held out says little. @racket[cv] divides the rows into folds,
trains a booster for each fold on the other rows, and gives the mean and the standard
deviation of the scores:

@examples[#:eval ev #:label #f
(define scores
  (cv patients
      #:folds 5
      #:rounds 200
      #:max-depth 3
      #:eta 0.1
      #:early-stopping-rounds 20))
(cv-result-best-iteration scores)
(cv-result-best-score scores)
(map car (cv-result-scores scores))
]

@racket[cv-result->dataframe] makes a DataFrame of the scores. The boosters are dropped,
unless you give @racket[#:keep-models? #t].

Rounds are counted from 0, so train the model on all rows with one round more than the
number of the best:

@examples[#:eval ev #:label #f
(define final
  (train patients
         #:rounds (add1 (cv-result-best-iteration scores))
         #:max-depth 3
         #:eta 0.1))
]

The same @racket[#:random-state] draws the same folds, and it has a default, so the scores
of several parameters can be compared:

@examples[#:eval ev #:label #f
(define (score depth)
  (cv-result-best-score
   (cv patients #:folds 5 #:rounds 200 #:max-depth depth #:eta 0.1
       #:early-stopping-rounds 20)))
(argmin score '(1 3 6))
]

Use @racket[#:stratified? #t] if some classes are rare. Rows that belong together, or
follow each other in time, need folds of your own: the rows to test in each, or a pair of
the rows to train on and those to test. For rows in the order of time, train on the earlier
ones:

@examples[#:eval ev #:label #f
(define in-time
  (cv patients
      #:folds (list (cons (range 0 200) (range 200 300))
                    (cons (range 0 300) (range 300 442)))))
(length (cv-result-folds in-time))
]

@secref["ex-cross-validation"] is a complete program.

@section[#:tag "metric-functions"]{Your own metric}

A @racket[#:metric-fn] gets the predictions for an evaluation set and its DMatrix after
each round, and returns a name and a number. That is printed, kept, and used to stop, as
the scores of XGBoost are. This one is the share of predictions within 50 of the truth:

@examples[#:eval ev #:label #f
(define (within-50 predictions dm)
  (define labels (dmatrix-label dm))
  (define near
    (count (lambda (p y) (< (abs (- p y)) 50)) (f32vector->list predictions) labels))
  (cons "within-50" (/ near (length labels))))

(define by-share
  (train dtrain
         #:rounds 1000
         #:max-depth 3
         #:eta 0.1
         #:evals (list (cons "valid" dvalid))
         #:metric-fn within-50
         #:early-stopping-rounds 20
         #:maximize? #t
         #:verbose-eval #f))
(booster-best-score by-share)
]

Without @racket[#:maximize?], the training would stop at the lowest share.

@section[#:tag "callbacks"]{Callbacks}

A callback runs before or after the training, or each of its rounds. One that returns
@racket[#t] for a round ends the training:

@examples[#:eval ev #:label #f
(define good-enough
  (training-callback
   #:after-iteration
   (lambda (model round scores)
     (~> scores (dict-ref "valid") (dict-ref "rmse") (< 60)))))

(define early
  (train dtrain
         #:rounds 1000
         #:max-depth 3
         #:eta 0.1
         #:evals (list (cons "valid" dvalid))
         #:callbacks (list good-enough)
         #:verbose-eval #f))
(booster-boosted-rounds early)
]

Three come with the package. @racket[early-stopping] stops by any metric of any set, and
can return only the rounds up to the best. @racket[learning-rate-scheduler] changes the
learning rate. @racket[training-checkpoint] saves the model every so many rounds:

@examples[#:eval ev #:label #f
(make-directory "checkpoints")

(define scheduled
  (train dtrain
         #:rounds 200
         #:max-depth 3
         #:evals (list (cons "train" dtrain) (cons "valid" dvalid))
         #:eval-metric '("mae" "rmse")
         #:callbacks
         (list (early-stopping #:rounds 20 #:metric-name "mae" #:save-best? #t)
               (learning-rate-scheduler (lambda (round) (* 0.1 (expt 0.99 round))))
               (training-checkpoint "checkpoints" #:interval 10))
         #:verbose-eval #f))
(directory-list "checkpoints")
]

@section[#:tag "continuing"]{Continuing a model}

@racket[#:from] adds rounds to a copy of a booster, or of a model in a file or in bytes:

@examples[#:eval ev #:label #f
(define longer (train dtrain #:rounds 25 #:from model))
(map booster-boosted-rounds (list model longer))

(save-model model "model.ubj")
(define from-file
  (train dtrain #:rounds 25 #:from "model.ubj" #:max-depth 3 #:eta 0.1))
(equal? (predict longer dtest) (predict from-file dtest))
]

A booster brings its parameters along. A file does not have them, so give them again.
The @tt{booster} cannot change, as a @racket["gblinear"] model has no trees, nor can the number of
outputs, such as @tt{num_class}.

@section[#:tag "named-objectives"]{An objective of XGBoost}

XGBoost has many objectives by name, such as @racket["reg:absoluteerror"],
@racket["count:poisson"] and @racket["survival:aft"]; the @secref["examples"] uses several.
@racket[train] in the reference has a table of those that give each row several numbers.

@racket["reg:squaredlog1perror"] compares logarithms, of 1 plus the number, so that an error
counts by its share of the label. The labels must be above -1. By this error, the metric
@tt{rmsle}, its model is better than that of the squared error:

@examples[#:eval ev #:label #f
(define (log-error objective)
  (~> (train dtrain
             #:rounds 50
             #:max-depth 3
             #:eta 0.1
             #:objective objective
             #:eval-metric "rmsle"
             #:evals (list (cons "valid" dvalid))
             #:verbose-eval #f)
      booster-eval-history
      (dict-ref "valid")
      (dict-ref "rmsle")
      last))
(map log-error '("reg:squarederror" "reg:squaredlog1perror"))
]

@section[#:tag '("objectives"
                 "The___objective-fn_keyword"
                 "Stepping_a_custom_objective_by_hand")]{Your own objective}

An @racket[#:objective-fn] is the loss to train with. It gets the raw scores of the model
for the training data, and returns the first and the second derivative of the loss of each
row by its score. For half the squared error these are the error and 1:

@examples[#:eval ev #:label #f
(define (squared-error scores dm)
  (define errors (map - (f32vector->list scores) (dmatrix-label dm)))
  (values errors (map (const 1) errors)))

(define own
  (train dtrain #:rounds 50 #:max-depth 3 #:eta 0.1 #:objective-fn squared-error))
]

@section[#:tag "several-targets"]{Several targets}

A model can predict several numbers for each row. Give the columns of all of them, or a
list for each row, as @racket[#:labels]. This one also predicts the blood sugar,
@tt{glu}:

@examples[#:eval ev #:label #f
(define diabetes (load-dataset-table 'diabetes))
(define two-targets
  (dmatrix diabetes #:labels '("response" "glu")))
(define by-target
  (train two-targets #:rounds 50 #:max-depth 3 #:eta 0.1))
(take (predict by-target two-targets) 2)
]

Each round has a tree for each target. With the parameter @tt{multi_strategy}, one tree
gives them all:

@examples[#:eval ev #:label #f
(define at-once
  (train two-targets
         #:rounds 50
         #:max-depth 3
         #:eta 0.1
         #:params '((multi_strategy . "multi_output_tree"))))
(map (compose1 length booster-dump) (list by-target at-once))
]

A fit takes several targets too, and has a keyword for the parameter:

@examples[#:eval ev #:label #f
(define both
  (xgb-regressor-fit diabetes
                     '("response" "glu")
                     #:n-estimators 50
                     #:max-depth 3
                     #:learning-rate 0.1
                     #:multi-strategy "multi_output_tree"))
(take (xgb-regressor-predict both diabetes) 2)
]

A classifier takes several labels per row too. These say whether the response
is over 150, and the blood sugar over its mean, which is 0 in this table:

@examples[#:eval ev #:label #f
(define (size number limit)
  (if (> number limit) 'high 'low))
(define sizes
  (for/list ([targets (in-list (dmatrix-label two-targets))])
    (map size targets '(150 0))))
(define by-size
  (xgb-classifier-fit diabetes
                      sizes
                      #:columns (dmatrix-feature-names two-targets)
                      #:n-estimators 50
                      #:max-depth 3))
(xgb-classifier-result-classes by-size)
(take (xgb-classifier-predict by-size diabetes) 3)
(take (xgb-classifier-predict-proba by-size diabetes) 3)
]

The two classes are the same for every label, and a probability is that of the second.

An evaluation set must have as many labels for each row as the training data. An
@racket[#:objective-fn] or @racket[#:metric-fn] gets the predictions row by row: see
@racket[train].

@section[#:tag "own-loop"]{Your own loop}

Zero rounds give a booster to train round by round. Before the first it predicts its first
score for every row, which comes from the labels and the objective: give the objective and
its parameters to @racket[train], not to @racket[booster-set-param!] afterwards.
@racket[booster-eval-one-iter] returns XGBoost's line of scores, and
@racket[parse-eval-line] reads it:

@examples[#:eval ev #:label #f
(define evals (list (cons "valid" dvalid)))
(define stepped
  (train dtrain #:rounds 0 #:max-depth 3 #:eta 0.1 #:evals evals #:verbose-eval #f))

(for ([round (in-range 50)])
  (booster-update-one-iter! stepped round dtrain))
(~> stepped
    (booster-eval-one-iter 49 evals)
    parse-eval-line
    (hash-ref "valid-rmse"))
(equal? (predict stepped dtest) (predict model dtest))
]

@racket[booster-train-one-iter!] does a round with derivatives that you give:

@examples[#:eval ev #:label #f
(define by-hand
  (train dtrain #:rounds 1 #:max-depth 3 #:eta 0.1 #:objective-fn squared-error))

(for ([round (in-range 1 50)])
  (define scores (predict by-hand dtrain #:output 'margin #:as 'f32vector))
  (define-values (gradient hessian) (squared-error scores dtrain))
  (booster-train-one-iter! by-hand round dtrain gradient hessian))
(equal? (predict by-hand dtest) (predict own dtest))
]

@(close-xgboost-eval ev)
