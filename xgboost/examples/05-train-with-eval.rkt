#lang scribble/lp2

@(require (for-label ffi/vector
                     racket/base
                     racket/match
                     xgboost))

@section[#:tag "ex-train-with-eval"]{Watching an evaluation set}

Given evaluation sets, @racket[train] scores them after each round. This example
trains a regressor while watching RMSE on both the training and a held-out split,
stops when the held-out score no longer improves, and predicts with the best round.

@chunk[<r05-require>
(require ffi/vector
         racket/match
         xgboost)]

@chunk[<r05-provide>
(provide run-example)]

@bold{The data.} Two non-overlapping splits of a @tt{y ≈ 2·x₀ + x₁ − x₂}
dataset --- eight training rows, four evaluation rows:

@chunk[<r05-data>
  (define dtrain
    (dmatrix (f32vector 1.0 2.0 0.5   2.0 1.0 1.5   3.0 0.5 0.0
                        0.5 3.0 2.0   4.0 2.0 1.0   1.5 1.5 0.5
                        2.5 3.5 1.5   0.0 1.0 0.0)
             #:ncol 3
             #:labels (f32vector 3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0)))
  (define deval
    (dmatrix (f32vector 2.0 0.5 0.5   1.0 1.0 1.0
                        3.5 1.0 0.5   0.5 0.5 0.5)
             #:ncol 3
             #:labels (f32vector 4.0 2.0 7.5 1.0)))]

@bold{Training.} The last set decides when to stop: here, after five rounds
without a better RMSE on @racket["eval"]. @racket[#:verbose-eval 10] prints every
tenth round and the last:

@chunk[<r05-train>
  (define model
    (train dtrain
           #:evals (list (cons "train" dtrain) (cons "eval" deval))
           #:objective "reg:squarederror"
           #:max-depth 2
           #:eta 0.5
           #:verbosity 0
           #:rounds 200
           #:early-stopping-rounds 5
           #:verbose-eval 10))]

@bold{The scores.} The booster has every round's, by set and metric:

@chunk[<r05-scores>
  (match-define `(("train" ("rmse" . ,train-scores)) ("eval" ("rmse" . ,eval-scores)))
    (booster-eval-history model))]

@bold{Predicting.} The model kept the five rounds after the best one;
@racket['best] leaves them out:

@chunk[<r05-predict>
  (define predictions (predict model deval #:iteration-range 'best))]

The harness @filepath{test/05-train-with-eval.rkt} prints the best round, its
score and the predictions.

@chunk[<r05-run>
(define (run-example)
  <r05-data>
  <r05-train>
  <r05-scores>
  <r05-predict>
  (values model train-scores eval-scores predictions))]

@chunk[<*>
  <r05-require>
  <r05-provide>
  <r05-run>]
