#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/file
                     racket/list
                     xgboost))

@section[#:tag '("ex-booster-snapshot" "ex-save-load" "ex-booster-lifecycle" "ex-booster-attrs")]{A training in two parts}

@margin-note{Source: @filepath{xgboost/examples/26-booster-snapshot.rkt}}

A long training may have to stop and go on in another process. The table
@racket['breast-cancer] has 30 measurements of each of 569 tumours, and whether the
@tt{diagnosis} is malignant, @racket["M"], or benign, @racket["B"] (W. Wolberg and others,
1993, from the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C5DW2B"]{doi:10.24432/C5DW2B}, under CC BY 4.0):

@chunk[<*>
(require datasets/core
         racket/file
         racket/list
         xgboost)

(provide note resumed-exactly?)

(define tumours (load-dataset-table 'breast-cancer))
(define diagnoses (vector->list (dataset-table-column tumours "diagnosis")))

(define dtrain
  (dmatrix tumours
           #:columns (remove* '("diagnosis" "id") (dataset-table-names tumours))
           #:labels (map (lambda (diagnosis) (if (equal? diagnosis "M") 1 0)) diagnoses)))

(define (fit rounds)
  (train dtrain
         #:objective "binary:logistic"
         #:rounds rounds
         #:max-depth 3
         #:eta 0.1))]

The first part trains 20 of 50 rounds and writes a @tech{snapshot}, which has the parameters
too. An attribute goes with it, here to say what is left to do:

@chunk[<*>
(define file (make-temporary-file "tumours-~a.snapshot"))

(define begun (fit 20))
(booster-set-attr! begun "rounds-left" "30")
(display-to-file (booster->bytes begun) file #:exists 'truncate)]

The second part reads it and trains the rest:

@chunk[<*>
(define restored (bytes->booster (file->bytes file)))
(delete-file file)

(define note (booster-attr restored "rounds-left"))
(define resumed
  (train dtrain #:from restored #:rounds (string->number note)))]

The model is the same as from one training of 50 rounds:

@chunk[<*>
(define resumed-exactly?
  (equal? (predict resumed dtrain) (predict (fit 50) dtrain)))

resumed-exactly?]

A file of @racket[save-model] is smaller and serves later versions of XGBoost, but has no
parameters: see @secref["saving"].
