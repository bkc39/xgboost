#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     racket/match
                     xgboost))

@section[#:tag "ex-quantile-regression"]{Quantiles}

@margin-note{Source: @filepath{xgboost/examples/08-quantile-regression.rkt}}

One number does not say how sure a model is. With several quantiles, a prediction is an
interval. This program predicts the 10th, 50th and 90th percentile of the response of the
patients of @secref["ex-regressor"]. The list in @tt{quantile_alpha} needs its parentheses:

@chunk[<*>
(require datasets/core
         racket/list
         racket/match
         xgboost)

(provide coverage intervals)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dmatrix-rows patients))))
(define dtest (dmatrix-slice patients test-rows))

(define model
  (train (dmatrix-slice patients training-rows)
         #:objective "reg:quantileerror"
         #:rounds 100
         #:max-depth 1
         #:eta 0.05
         #:params '((quantile_alpha . "(0.1,0.5,0.9)"))))

(define intervals (predict model dtest))
(take intervals 3)]

Four of five responses should lie between the outer two. On new patients it is about two of
three, so measure this before you rely on such an interval:

@chunk[<*>
(define inside
  (count (match-lambda** [((list low _ high) response) (<= low response high)])
         intervals
         (dmatrix-label dtest)))
(define coverage (/ inside (length intervals)))

(exact->inexact coverage)]
