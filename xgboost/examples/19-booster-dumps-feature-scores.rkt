#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/dict
                     racket/list
                     threading
                     xgboost))

@section[#:tag "ex-booster-dumps"]{What a model has learned}

@margin-note{Source: @filepath{xgboost/examples/19-booster-dumps-feature-scores.rkt}}

This program looks into a model of the patients of @secref["ex-regressor"]: at a tree, and at
how much each feature moves the predictions:

@chunk[<*>
(require datasets/core
         racket/dict
         racket/list
         threading
         xgboost)

(provide effects model patients shares)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define model (train patients #:rounds 50 #:max-depth 3 #:eta 0.1))

(printf "the first tree:\n~a" (first (booster-dump model)))]

The SHAP values of a patient say how much each feature adds to the prediction or takes from it.
The last of them is the same for all patients. A feature with a large mean size matters most, and
here these are @tt{ltg}, from a blood test, and the body mass index @tt{bmi}:

@chunk[<*>
(define shares (predict model patients #:output 'contribs))

(define (mean values)
  (/ (apply + values) (length values)))
(define (mean-size values)
  (mean (map abs values)))

(define effects
  (~> (apply map list shares)
      (drop-right 1)
      (map mean-size _)
      (map cons (booster-feature-names model) _)
      (sort > #:key cdr)))

(for ([(feature size) (in-dict effects)])
  (printf "mean size for ~a: ~a\n" feature size))]
