#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     racket/base
                     "../../main.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "choosing"]{Fits, @racket[train] and @racket[cv]}

@tabular[#:style 'boxed #:column-properties '(left left) #:row-properties '(bottom-border ())
 (list
  (list @bold{To} @bold{use})
  (list "predict numbers, or classes with labels of any kind"
        @elem{@racket[xgb-regressor-fit], @racket[xgb-classifier-fit]})
  (list "rank rows within queries" @racket[xgb-ranker-fit])
  (list "train a random forest"
        @elem{@racket[xgb-rf-regressor-fit], @racket[xgb-rf-classifier-fit]})
  (list "give an objective, metrics or callbacks of your own, continue a model, train on
         survival times, or use a DMatrix again"
        @racket[train])
  (list "choose parameters, or the number of rounds, on little data"
        @elem{@racket[cv], then a fit or @racket[train]: see @secref["cross-validation"]})
  (list "train on much data in less memory"
        @elem{a fit, or @racket[train] with a @racket[quantile-dmatrix]: see
              @secref["guide-quantile"]})
  (list "do something between two rounds" @elem{a loop of your own: see @secref["own-loop"]}))]

On a CPU, a fit and @racket[train] give the same model for the same parameters. On a GPU the
numbers may differ, as the CPU makes the bins of most fits. After early stopping a fit predicts
with the rounds up to the best, and @racket[predict] on its booster with all.

The table @racket['diabetes] has ten features of 442 patients, and in @tt{response} how far
the disease went in a year (B. Efron and others, @italic{Least Angle Regression}, 2004, from
the R package @tt{lars}, under GPL-2):

@examples[#:eval ev #:label #f
(require datasets/core xgboost)

(define patients (load-dataset-table 'diabetes))

(define fit
  (xgb-regressor-fit patients "response"
                     #:n-estimators 50
                     #:learning-rate 0.1
                     #:max-depth 3))

(define model
  (train patients
         #:labels "response"
         #:rounds 50
         #:eta 0.1
         #:max-depth 3))

(equal? (xgb-regressor-predict fit patients)
        (predict model patients #:columns (booster-feature-names model)))
]

A fit finds its features in a table that has other columns too, here @tt{response}.
@racket[predict] wants exactly the features, so @racket[#:columns] selects them.

These names differ:

@tabular[#:style 'boxed #:column-properties '(left left) #:row-properties '(bottom-border ())
 (list
  (list @bold{In a fit} @elem{@bold{In} @racket[train] @bold{and} @racket[cv]})
  (list @elem{the second argument} @elem{@racket[#:labels], numbers only})
  (list @racket[#:n-estimators] @racket[#:rounds])
  (list @racket[#:learning-rate] @racket[#:eta])
  (list @racket[#:sample-weight] @racket[#:weights])
  (list @elem{@racket[#:eval-set], pairs of data and targets}
        @elem{@racket[#:evals] in @racket[train], pairs of a name and a set: see
              @secref["early-stopping"]})
  (list @racket[#:random-state]
        @elem{@racket['seed] in @racket[#:params]; the @racket[#:random-state] of
              @racket[cv] draws the folds}))]

@section[#:tag '("parameters" "The___params_bundle" "Keyword_conveniences")]{Parameters}

The usual parameters are keywords. @racket[#:params] takes any
@hyperlink["https://xgboost.readthedocs.io/en/release_3.5.0/parameter.html"]{parameter of
XGBoost}, in a hash or an association list. A symbol may have hyphens for underscores:

@examples[#:eval ev #:label #f
(define leafy
  (train patients
         #:labels "response"
         #:max-depth 0
         #:params '((max-leaves . 8)
                    (grow-policy . "lossguide")
                    (min-child-weight . 5))))
]

A keyword wins over the same parameter in @racket[#:params]. Here the depth is 3:

@examples[#:eval ev #:label #f
(define shallow
  (train patients #:labels "response" #:max-depth 3 #:params '((max-depth . 6))))
(equal? (booster->model-bytes shallow)
        (booster->model-bytes (train patients #:labels "response" #:max-depth 3)))
]

There are two exceptions. The metrics of @racket[#:eval-metric] come after those of
@racket[#:params], and do not replace them. And XGBoost has a second name for some
parameters: @tt{learning_rate} in @racket[#:params] wins over @racket[#:eta].

@racket[xgb-regressor-params] and its like check the hyperparameters of a fit, and keep
them for several:

@examples[#:eval ev #:label #f
(define params (xgb-regressor-params #:learning-rate 0.1 #:max-depth 3))

(define same-fit
  (xgb-regressor-fit patients "response" #:params params #:n-estimators 50))
(equal? (xgb-regressor-predict same-fit patients) (xgb-regressor-predict fit patients))
]

That hash is only for a fit. @racket[train] and @racket[cv] refuse it, as some of its
entries are not XGBoost's.

@subsection[#:tag '("changing-parameters" "Updating_a_booster_s_parameters")]{Changing the parameters of a booster}

@racket[booster-set-param!] sets a parameter for the rounds that come:

@examples[#:eval ev #:label #f
(booster-set-param! model 'eta 0.01)
(define longer (train patients #:labels "response" #:rounds 10 #:from model))
(booster-boosted-rounds longer)
]

@(close-xgboost-eval ev)
