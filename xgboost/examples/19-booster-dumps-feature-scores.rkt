#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag "ex-booster-dumps"]{What a model has learned}

@margin-note{Source: @filepath{xgboost/examples/19-booster-dumps-feature-scores.rkt}}

This program looks into a model of the patients of @secref["ex-regressor"]: at a tree, and at
how much each feature moves the predictions:

@chunk[<*>
(require datasets/core
         racket/list
         xgboost)

(provide effects model patients shares)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define model (train patients #:rounds 50 #:max-depth 3 #:eta 0.1))

(display (first (booster-dump model)))]

The SHAP values of a patient say how much each feature adds to the prediction or takes from it.
The last of them is the same for all patients. A feature with a large mean size matters most, and
here these are @tt{ltg}, from a blood test, and the body mass index @tt{bmi}:

@chunk[<*>
(define shares (predict model patients #:output 'contribs))

(define (mean-size values)
  (/ (apply + (map abs values)) (length values)))
(define effects
  (sort (map cons
             (booster-feature-names model)
             (map mean-size (drop-right (apply map list shares) 1)))
        >
        #:key cdr))

effects]
