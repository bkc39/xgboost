#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     racket/base
                     racket/list
                     "../../main.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "getting-started"]{Getting Started}

This chapter trains a classifier that tells malignant tumours from benign ones, and
saves it.

@section[#:tag '("installation" "Installation")]{Installation}

@commandline{raco pkg install xgboost}

This also installs the XGBoost library, for Linux on x86_64 and aarch64 with glibc 2.17
or later, and for macOS 12 or later on Apple silicon. To train on an NVIDIA GPU, see
@secref["gpu-training"].

@section[#:tag "first-data"]{The data}

The table @racket['breast-cancer] of @racketmodname[datasets/core] has 30 measurements of
each of 569 tumours, and its @tt{diagnosis}: @racket["M"] for malignant or @racket["B"]
for benign (W. Wolberg and others, 1993, from the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C5DW2B"]{doi:10.24432/C5DW2B}, under CC BY 4.0).

@examples[#:eval ev #:label #f
(require datasets/core
         racket/list
         xgboost)

(define tumours (load-dataset-table 'breast-cancer))
(define features (remove* '("id" "diagnosis") (dataset-table-names tumours)))
(take features 3)
]

The @tt{id} identifies the patient, so it is not a feature. Every fourth tumour is kept to
test the model, and every fourth to decide when to stop the training:

@examples[#:eval ev #:label #f
(define (select table rows)
  (dataset-table (dataset-table-names table)
                 (for/list ([column (in-vector (dataset-table-columns table))])
                   (for/list ([i (in-list rows)])
                     (vector-ref column i)))))

(define (every-fourth start)
  (range start (dataset-table-row-count tumours) 4))

(define test (select tumours (every-fourth 0)))
(define valid (select tumours (every-fourth 1)))
(define training (select tumours (append (every-fourth 2) (every-fourth 3))))
]

@section[#:tag "first-fit"]{Training}

@racket[xgb-classifier-fit] takes the table and the name of the column to predict. It
prints the loss on @racket[valid] after every 25th round, and stops when the loss has not
improved for 20 rounds:

@examples[#:eval ev #:label #f
(define fit
  (xgb-classifier-fit training "diagnosis"
                      #:columns features
                      #:n-estimators 500
                      #:learning-rate 0.1
                      #:max-depth 3
                      #:eval-set (list (cons valid "diagnosis"))
                      #:early-stopping-rounds 20
                      #:verbose-eval 25))
]

@section[#:tag "first-predictions"]{Predictions}

A prediction is a diagnosis. It uses the rounds up to the best one. This is the share of
the tumours in @racket[test] whose diagnosis is right:

@examples[#:eval ev #:label #f
(define diagnoses (vector->list (dataset-table-column test "diagnosis")))

(define (accuracy fit)
  (/ (count equal? (xgb-classifier-predict fit test) diagnoses)
     (length diagnoses)))

(exact->inexact (accuracy fit))
]

The probabilities of the classes are in the order of @racket[xgb-classifier-result-classes]:

@examples[#:eval ev #:label #f
(xgb-classifier-result-classes fit)
(take (xgb-classifier-predict-proba fit test) 3)
]

@section[#:tag "first-file"]{Saving}

The fit holds a booster, which is XGBoost's model. Its file keeps the classes and the best
round, so the loaded fit predicts the same:

@examples[#:eval ev #:label #f
(save-model (xgb-classifier-result-booster fit) "tumours.ubj")

(define loaded (booster->xgb-classifier-result (load-model "tumours.ubj")))
(= (accuracy loaded) (accuracy fit))
]

@secref["choosing"] says when to use @racket[train] and @racket[cv] instead of a fit. The
@secref["examples"] are complete programs, one for each kind of task.

@(close-xgboost-eval ev)
