#lang scribble/lp2

@(require (for-label racket/base
                     racket/list
                     racket/match
                     xgboost
                     xgboost/private/demo-utils))

@section[#:tag "ex-cross-validation"]{Cross-validation}

With 442 patients, a held-out set is small, and its score depends on who is in it.
@racket[cv] lets every row be held out once. Here it finds how deep the trees should be
and how many rounds to train.

@chunk[<r32-require>
(require racket/list
         racket/match
         xgboost
         xgboost/private/demo-utils)]

@chunk[<r32-provide>
(provide run-example)]

@bold{The data.} Ten measurements of a patient, and how far the disease had come a year
later:

@chunk[<r32-data>
  (define patients (load-diabetes))
  (define dtrain
    (dmatrix (map (lambda (row) (drop-right row 1)) patients)
             #:labels (map last patients)))]

@bold{One cross-validation.} Five boosters are trained, each without a fifth of the
rows, and scored on that fifth after each round. The training stops when the mean of the
five scores has not improved for 20 rounds:

@chunk[<r32-cv>
  (define (validate depth)
    (cv dtrain
        #:folds 5
        #:rounds 500
        #:early-stopping-rounds 20
        #:eta 0.05
        #:max-depth depth))]

@bold{Choosing.} The folds are drawn from @racket[#:random-state], so every depth is
judged by the same ones:

@chunk[<r32-choose>
  (define results
    (for/list ([depth (in-list '(1 2 3 6))])
      (cons depth (validate depth))))
  (match-define (cons depth best)
    (argmin (compose1 cv-result-best-score cdr) results))]

@bold{The model.} The boosters of the folds have not seen all rows. Train one that does,
with the depth and the number of rounds that were best; rounds count from 0:

@chunk[<r32-train>
  (define model
    (train dtrain
           #:rounds (add1 (cv-result-best-iteration best))
           #:eta 0.05
           #:max-depth depth))]

The harness @filepath{test/32-cross-validation.rkt} prints the best score of each depth
and the last rounds of the best one, as a DataFrame of @racket[cv-result->dataframe].

@chunk[<r32-run>
(define (run-example)
  <r32-data>
  <r32-cv>
  <r32-choose>
  <r32-train>
  (values results best model))]

@chunk[<*>
  <r32-require>
  <r32-provide>
  <r32-run>]
