#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/dict
                     racket/list
                     racket/match
                     xgboost))

@section[#:tag "ex-cross-validation"]{Depth and rounds by cross-validation}

@margin-note{Source: @filepath{xgboost/examples/32-cross-validation.rkt}}

@racket[cv] holds out every row once, so it can compare settings on little data. Here it finds
how deep the trees should be, and how many rounds to train, for the 442 patients of
@secref["ex-regressor"]. Each depth is scored on five folds, until the mean error has not
fallen for 20 rounds:

@chunk[<*>
(require datasets/core
         racket/dict
         racket/list
         racket/match
         xgboost)

(provide best depth model results)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))

(define (validate depth)
  (cv patients
      #:folds 5
      #:rounds 500
      #:early-stopping-rounds 20
      #:eta 0.05
      #:max-depth depth))]

The folds depend only on @racket[#:random-state], so all depths have the same ones. Shallow
trees are better here, and depth 6, XGBoost's default, is the worst:

@chunk[<*>
(define results
  (for/list ([depth (in-list '(1 2 3 6))])
    (cons depth (validate depth))))

(for ([(depth scores) (in-dict results)])
  (printf "depth ~a: error ~a\n" depth (cv-result-best-score scores)))]

Each booster of a fold has seen only a part of the rows. So train the final model on all of
them, with the best depth and number of rounds. Rounds count from 0:

@chunk[<*>
(match-define (cons depth best)
  (argmin (compose1 cv-result-best-score cdr) results))

(define model
  (train patients
         #:rounds (add1 (cv-result-best-iteration best))
         #:eta 0.05
         #:max-depth depth))

(printf "final model: depth ~a, ~a rounds\n" depth (booster-boosted-rounds model))]
