#lang scribble/lp2

@(require (for-label ffi/vector
                     racket/base
                     racket/dict
                     racket/list
                     xgboost))

@section[#:tag "ex-callbacks"]{Metrics, callbacks and continuing}

XGBoost's own metrics do not always say what matters. This example scores each round
by the share of predictions that are close enough, stops when half of them are, and
then continues from that model until the share no longer grows.

@chunk[<r31-require>
(require ffi/vector
         racket/dict
         racket/list
         xgboost)]

@chunk[<r31-provide>
(provide run-example)]

@bold{The data.} Prices that grow with the area and fall with the distance, plus a
disturbance; every fourth house is held out:

@chunk[<r31-data>
  (define houses
    (for/list ([i (in-range 160)])
      (define area (+ 40.0 (modulo (* i 37) 90)))
      (define distance (/ (modulo (* i 23) 40) 4.0))
      (define disturbance (- (modulo (* i 17) 11) 5.0))
      (list area distance (+ (* 2.0 area) (* -6.0 distance) disturbance))))
  (define (houses->dmatrix some-houses)
    (dmatrix (for/list ([house (in-list some-houses)]) (drop-right house 1))
             #:labels (map last some-houses)
             #:feature-names '("area" "distance")))
  (define-values (held-out rest)
    (partition (lambda (house) (zero? (modulo (index-of houses house) 4))) houses))
  (define dtrain (houses->dmatrix rest))
  (define dvalid (houses->dmatrix held-out))]

@bold{The metric.} A metric function gets the predictions and the DMatrix, and returns
a name and a number:

@chunk[<r31-metric>
  (define (share-within-10 predictions data)
    (define close
      (for/sum ([label (in-list (dmatrix-label data))]
                [i (in-naturals)])
        (if (< (abs (- (f32vector-ref predictions i) label)) 10.0) 1 0)))
    (cons "within-10" (/ close (dmatrix-rows data))))]

@bold{Your own callback.} A procedure called after each round gets the model, the round
and the scores so far. Training stops when it returns @racket[#t]:

@chunk[<r31-callback>
  (define (half-are-close? _model _round history)
    (>= (last (dict-ref (dict-ref history "valid") "within-10")) 0.5))]

@bold{Training.} The limit of 300 rounds is never reached:

@chunk[<r31-train>
  (define evals (list (cons "valid" dvalid)))
  (define first-model
    (train dtrain
           #:rounds 300
           #:evals evals
           #:params '((max_depth . 3) (verbosity . 0))
           #:metric-fn share-within-10
           #:callbacks (list (training-callback #:after-iteration half-are-close?))
           #:verbose-eval #f))]

@bold{Continuing.} The new rounds are added to those of @racket[first-model], which
does not change. Each learns a little less than the one before. More is better here,
which the metric's name cannot tell, and the model that @racket[train] returns has the
rounds up to the best only:

@chunk[<r31-continue>
  (define best-model
    (train dtrain
           #:from first-model
           #:rounds 300
           #:evals evals
           #:metric-fn share-within-10
           #:callbacks
           (list (learning-rate-scheduler (lambda (round) (* 0.3 (expt 0.95 round))))
                 (early-stopping #:rounds 10 #:maximize? #t #:save-best? #t))
           #:verbose-eval #f))]

The harness @filepath{test/31-callbacks.rkt} prints the rounds and the share of both
models.

@chunk[<r31-run>
(define (run-example)
  <r31-data>
  <r31-metric>
  <r31-callback>
  <r31-train>
  <r31-continue>
  (values first-model best-model))]

@chunk[<*>
  <r31-require>
  <r31-provide>
  <r31-run>]
