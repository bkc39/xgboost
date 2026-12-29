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
(define (every-fourth start)
  (range start (dmatrix-rows patients) 4))

(define (intervals start)
  (define training-rows (append-map every-fourth (remv start '(0 1 2 3))))
  (define model
    (train (dmatrix-slice patients training-rows)
           #:objective "reg:quantileerror"
           #:rounds 100
           #:max-depth 1
           #:eta 0.05
           #:params '((quantile_alpha . "(0.1,0.5,0.9)"))))
  (predict model (dmatrix-slice patients (every-fourth start))))

(printf "quantiles of the first patient: ~a\n" (first (intervals 0)))]

Four of five responses should lie between the outer two. That is not certain for patients
that the model has not seen, so measure it before you rely on such an interval. Here each
quarter of the patients is predicted by a model of the others:

@chunk[<*>
(define (inside start)
  (count (match-lambda** [((list low _ high) response) (<= low response high)])
         (intervals start)
         (dmatrix-label (dmatrix-slice patients (every-fourth start)))))
(define coverage
  (/ (apply + (map inside '(0 1 2 3))) (dmatrix-rows patients)))

(printf "share of the responses inside: ~a\n" (exact->inexact coverage))]
