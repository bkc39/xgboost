#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     racket/math
                     threading
                     xgboost))

@section[#:tag '("ex-param-recipes" "recipes")]{Constraints and dropped trees}

@margin-note{Source: @filepath{xgboost/examples/28-param-recipes.rkt}}

Some features of XGBoost are only parameters of an ordinary training.

@subsection[#:tag '("recipe-monotonic" "Monotonic_constraints")]{Monotonic constraints}

A heavier car does not go farther on a gallon, but a model of a few cars can say so by chance.
The table @racket['mtcars] has the fuel economy @tt{mpg}, the weight @tt{wt} and the power
@tt{hp} of 32 cars (R Core Team, from the R package @tt{datasets}, under GPL-2 or GPL-3).
@hyperlink["https://xgboost.readthedocs.io/en/stable/tutorials/monotonic.html"]{@tt{monotone_constraints}}
has a number for each feature: 1 if the prediction must not fall as the feature grows, -1 if
it must not rise, and 0 for no constraint:

@chunk[<*>
(require datasets/core
         racket/list
         racket/math
         threading
         xgboost)

(provide constrained free grouped largest-interactions mean-rmse model-rmse rise ungrouped)

(define cars (load-dataset-table 'mtcars))

(define (train-on features . params)
  (train cars
         #:labels "mpg"
         #:columns features
         #:rounds 50
         #:max-depth 3
         #:eta 0.1
         #:params params))

(define free (train-on '("wt" "hp")))
(define constrained (train-on '("wt" "hp") '(monotone_constraints . "(-1,-1)")))]

These are the largest rises of the prediction as a car of 150 horsepower gets heavier. With
the constraint there is none:

@chunk[<*>
(define weights (range 1.5 5.6 0.1))
(define heavier
  (dataset-table '("wt" "hp") (list weights (make-list (length weights) 150))))

(define (rise model)
  (define predictions (predict model heavier))
  (apply max (map - (rest predictions) (drop-right predictions 1))))

(printf "largest rise, free: ~a\n" (rise free))
(printf "largest rise, constrained: ~a\n" (rise constrained))]

@subsection[#:tag '("recipe-interaction" "Feature_interaction_constraints")]{Interaction constraints}

@hyperlink["https://xgboost.readthedocs.io/en/stable/tutorials/feature_interaction_constraint.html"]{@tt{interaction_constraints}}
says which features may be on one path of a tree. Here the weight and the power may, and
@tt{qsec}, the time for a quarter of a mile, is alone:

@chunk[<*>
(define features '("wt" "hp" "qsec"))
(define ungrouped (train-on features))
(define grouped (train-on features '(interaction_constraints . "[[0,1],[2]]")))]

The output @racket['interactions] is a matrix for each row. These are the largest interactions
of @tt{qsec} with the weight and with the power. With the constraint they are 0:

@chunk[<*>
(define (largest-interactions model)
  (define qsec-rows
    (map third (predict model cars #:columns features #:output 'interactions)))
  (for/list ([column (in-list (take (apply map list qsec-rows) 2))])
    (apply max (map abs column))))

(printf "largest interactions, free: ~a\n" (largest-interactions ungrouped))
(printf "largest interactions, constrained: ~a\n" (largest-interactions grouped))]

@subsection[#:tag '("recipe-dart" "DART_booster")]{Dropped trees}

The booster
@hyperlink["https://xgboost.readthedocs.io/en/stable/tutorials/dart.html"]{@tt{dart}} leaves
out some of the trees when it learns the next, so that the later trees count too. In each
round, @tt{skip_drop} is the chance to leave out none, and @tt{rate_drop} is the share to
leave out otherwise. This is a model of the patients of @secref["ex-regressor"], and its error
next to that of the mean:

@chunk[<*>
(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dmatrix-rows patients))))
(define dtest (dmatrix-slice patients test-rows))

(define dart
  (train (dmatrix-slice patients training-rows)
         #:rounds 200
         #:max-depth 4
         #:eta 0.1
         #:params '((booster . "dart") (rate_drop . 0.1) (skip_drop . 0.5))))

(define responses (dmatrix-label dtest))
(define (mean values)
  (/ (apply + values) (length values)))
(define (rmse predictions)
  (~> (map (compose1 sqr -) predictions responses) mean sqrt))

(define model-rmse (rmse (predict dart dtest)))
(define mean-rmse (rmse (make-list (length responses) (mean responses))))

(printf "error of the model: ~a\n" model-rmse)
(printf "error of the mean: ~a\n" mean-rmse)]
