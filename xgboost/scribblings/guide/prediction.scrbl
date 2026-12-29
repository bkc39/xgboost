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
         #:labels (for/list ([name (in-vector (dataset-table-column wine "cultivar"))])
                    (sub1 (string->number name)))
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

Rows without names need only the right number of features. @racket[#:validate-features? #f]
skips the check of the names, but not that of the number. A model with categories also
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

@racket['interactions] divides it among pairs of features. @racket['approx-contribs] is a
faster approximation of the first. @racket['leaf] is the leaf of
each tree in which the row ends. @racket[predict] in the reference has the shape of each.

@section[#:tag "ranges"]{A range for each prediction}

One number does not say how sure a model is. @racket["reg:normal"] gives two for each row:
the mean, and the logarithm of the variance. A normal distribution has 95% of its values
within 1.96 standard deviations of the mean, so they make a range. This model of the
@racket['diabetes] table, which @secref["choosing"] describes, keeps every fourth patient
to test it:

@examples[#:eval ev #:label #f
(require racket/match)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4))) (range (dmatrix-rows patients))))
(define test (dmatrix-slice patients test-rows))
(define normal
  (train (dmatrix-slice patients training-rows)
         #:objective "reg:normal"
         #:rounds 50
         #:max-depth 2
         #:eta 0.1))

(define ranges
  (for/list ([row (in-list (predict normal test))])
    (match-define (list mean log-variance) row)
    (define half (* 1.96 (exp (/ log-variance 2))))
    (list (- mean half) (+ mean half))))
(first ranges)
]

The 95% are the model's claim. Measure the share on rows that it has not seen:

@examples[#:eval ev #:label #f
(define inside
  (count (match-lambda** [((list low high) response) (<= low response high)])
         ranges
         (dmatrix-label test)))
(/ inside (length ranges) 1.0)
]

105 of the 111 are inside, or 95%. A model that follows the training rows too closely claims
too much: with 100 rounds of depth 3 it is 88%. For another share, or if the errors are not
normal, train the quantiles themselves, as @secref["ex-quantile-regression"] does.
@racket["reg:expectileerror"] gives expectiles, which are to the mean what quantiles are to
the median. They never cross in a row:

@examples[#:eval ev #:label #f
(define expectiles
  (train (dmatrix-slice patients training-rows)
         #:objective "reg:expectileerror"
         #:params '((expectile_alpha 0.1 0.5 0.9))
         #:rounds 50
         #:max-depth 2
         #:eta 0.1))
(first (predict expectiles test))
]

@section[#:tag "rounds"]{Rounds and starting scores}

@racket[#:iteration-range] is a pair of the first round to use and the one after the last.
An end of 0 means all that follow, so the default, @racket['(0 . 0)], is all rounds.
@racket['best] means the rounds up to the best one, for a model that stopped early:

@examples[#:eval ev #:label #f
(define first-half (booster-slice alcohol 0 10))
(define second-half (booster-slice alcohol 10 20))

(equal? (predict alcohol X #:iteration-range '(0 . 10)) (predict first-half X))
(equal? (predict alcohol X #:iteration-range '(10 . 0)) (predict second-half X))
]

@racket[#:base-margin] is the raw score to start from, such as that of another model. Raw
data takes it in @racket[predict], and a DMatrix holds its own:

@examples[#:eval ev #:label #f
(define both-halves
  (predict second-half wine
           #:columns (booster-feature-names alcohol)
           #:base-margin (predict first-half X #:output 'margin)))
(take both-halves 3)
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
(define columns (map (compose1 f32vector exact->inexact) bottle))
(equal? (inplace-predict-columns alcohol columns) (inplace-predict alcohol (list bottle)))
]

XGBoost uses a thread for each processor also for a single row, and on a busy machine it may
wait for them longer than it predicts. A server of few rows needs only one. A model from
@racket[load-model] has no such parameter, as @racket[save-model] does not keep it: set it
after each load.

@examples[#:eval ev #:label #f
(booster-set-param! alcohol "nthread" 1)
(inplace-predict alcohol (list bottle))
]

@(close-xgboost-eval ev)
