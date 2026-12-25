#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     ffi/vector
                     racket/base
                     racket/list
                     "../../main.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "prediction"]{Prediction}

@racket[predict] takes a booster and a @tech{DMatrix}, or any data that @racket[dmatrix]
takes. The result is a list with one entry for each row. The @racket['wine] table has 13
measurements of 178 wines from three @tt{cultivar}s (S. Aeberhard and M. Forina, 1991, from
the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C5PC7J"]{doi:10.24432/C5PC7J}, under CC BY 4.0). A
model of the alcohol predicts a number:

@examples[#:eval ev #:label #f
(require datasets/core ffi/vector racket/list xgboost)

(define wine (load-dataset-table 'wine))
(define measurements (remove "cultivar" (dataset-table-names wine)))
(define X (dmatrix wine #:columns (remove "alcohol" measurements)))
(dmatrix-set-label! X (dataset-table-column wine "alcohol"))

(define alcohol (train X #:rounds 20 #:max-depth 3))
(take (predict alcohol X) 3)
]

An entry is a list where a row has several numbers, such as the probabilities of three
cultivars:

@examples[#:eval ev #:label #f
(define cultivar
  (train wine
         #:columns measurements
         #:labels (map (lambda (name) (sub1 (string->number name)))
                       (vector->list (dataset-table-column wine "cultivar")))
         #:objective "multi:softprob"
         #:num-class 3
         #:rounds 20
         #:max-depth 3))
(first (predict cultivar wine #:columns measurements))
]

With @racket["multi:softmax"] it is the class, and with @racket["binary:logistic"] the
probability of class 1. A fit of @racket[xgb-classifier-fit] predicts the labels
themselves.

@racket[#:as 'f32vector] gives all numbers in one vector, row by row, and
@racket[#:as 'predictions] adds their shape:

@examples[#:eval ev #:label #f
(define all (predict cultivar wine #:columns measurements #:as 'predictions))
(predictions-shape all)
(f32vector-length (predictions-vector all))
]

@section[#:tag '("feature-names" "Feature_names")]{Feature names}

A model trained on data with names knows its features by them. Data with names must have the
same ones in the same order:

@examples[#:eval ev #:label #f
(eval:error (predict alcohol wine))
(take (predict alcohol wine #:columns (booster-feature-names alcohol)) 3)
]

Rows without names need only the right number of features. A model with categories also
needs names, to know which column is text: see @secref["guide-categories"].

@section[#:tag '("outputs" "Choosing_what_to_predict")]{What to predict}

@racket[#:output] is @racket['value] by default. @racket['margin] is the raw score, before
it becomes a probability or a count:

@examples[#:eval ev #:label #f
(first (predict cultivar wine #:columns measurements #:output 'margin))
]

@racket['contribs] divides the raw score among the features: a number for each, and at the
end what the model gives before it sees any of them. They sum to the raw score:

@examples[#:eval ev #:label #f
(define shares (first (predict alcohol X #:output 'contribs)))
(length shares)
(define score (first (predict alcohol X #:output 'margin)))
(< (abs (- (apply + shares) score)) 1e-3)
]

@racket['interactions] divides it among pairs of features. Both have an approximation,
@racket['approx-contribs] and @racket['approx-interactions]. @racket['leaf] is the leaf of
each tree in which the row ends. @racket[predict] in the reference has the shape of each.

@section[#:tag "rounds"]{Rounds and starting scores}

@racket[#:iteration-range] is a pair of the first round to use and the one after the last;
@racket['best] means the rounds up to the best one, for a model that stopped early:

@examples[#:eval ev #:label #f
(define ten (predict alcohol X #:iteration-range '(0 . 10) #:output 'margin))
(define rest (predict alcohol X #:iteration-range '(10 . 20) #:output 'margin))
(equal? ten (predict (booster-slice alcohol 0 10) X #:output 'margin))
]

@racket[#:base-margin] is the raw score to start from, such as that of another model:

@examples[#:eval ev #:label #f
(define first-half (booster-slice alcohol 0 10))
(define second-half (booster-slice alcohol 10 20))
(dmatrix-set-base-margin! X (predict first-half X #:output 'margin))
(take (predict second-half X) 3)
]

@section[#:tag '("in-place" "In-place_prediction")]{In-place prediction}

@racket[inplace-predict] predicts without making a DMatrix, for a server that gets a few
rows at a time. It gives values and margins only:

@examples[#:eval ev #:label #f
(define bottle
  (for/list ([name (in-list (booster-feature-names alcohol))])
    (vector-ref (dataset-table-column wine name) 0)))
(inplace-predict alcohol (list bottle))
]

@racket[inplace-predict-csr] and @racket[inplace-predict-columns] take the same data in the
layouts of @racket[csr->dmatrix] and @racket[columns->dmatrix]:

@examples[#:eval ev #:label #f
(define columns
  (for/list ([value (in-list bottle)])
    (f32vector (exact->inexact value))))
(equal? (inplace-predict-columns alcohol columns) (inplace-predict alcohol (list bottle)))
]

@(close-xgboost-eval ev)
