#lang racket/base

;; Tables with columns of text together with the other options of training and
;; prediction: hooks, callbacks, a model to go on from, ranges of rounds and margins.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           "categorical-table.rkt"
           "fixtures.rkt")

  (define table (columns->table toy))
  (define labeled (columns->table `(,@toy ("y" ,@toy-labels))))
  (define all-colors '(("color" "blue" "green" "red")))
  (define codes (columns->codes toy all-colors))
  (define dtrain (dmatrix table #:labels toy-labels #:categorical #t))

  (define small '((min_child_weight . 0) (lambda . 0) (verbosity . 0)))

  (define (fit-labeled #:rounds [rounds 4] #:from [from #f] #:eta [eta #f] . callbacks)
    (train labeled
           #:labels "y"
           #:categorical (not from)
           #:params small
           #:rounds rounds
           #:eta eta
           #:evals (list (cons "same" labeled))
           #:verbose-eval #f
           #:from from
           #:callbacks callbacks))

  (define plain (fit-labeled))

  (define (by-codes model #:iteration-range [range '(0 . 0)])
    (predict model codes #:validate-features? #f #:iteration-range range))

  (test-case "hooks predict from the table, and may return a slice, which reads it too"
    (define predicted '())
    (define (keep-prediction! model _round _scores)
      (set! predicted (cons (predict model table) predicted)))
    (define (first-half model)
      (booster-slice model 0 2))
    (define model
      (fit-labeled (training-callback #:after-iteration keep-prediction!
                                      #:after-training first-half)))
    (check-equal? (reverse predicted)
                  (for/list ([rounds (in-list '(1 2 3 4))])
                    (by-codes plain #:iteration-range (cons 0 rounds))))
    (check-equal? (booster-categories model) all-colors)
    (check-equal? (predict model table) (by-codes plain #:iteration-range '(0 . 2))))

  (test-case "a hook that trains another model does not change the rows that are sampled"
    (define params (cons '(subsample . 0.5) small))
    (define (fit-sampled . callbacks)
      (train table #:labels toy-labels #:categorical #t #:params params #:rounds 3
             #:callbacks callbacks))
    (define (train-another _model)
      (void (train codes #:labels toy-labels #:params params #:rounds 1)))
    (check-equal? (predict (fit-sampled (training-callback #:before-training train-another)) table)
                  (predict (fit-sampled) table)))

  (test-case "callbacks: a schedule, the best rounds, and a checkpoint to go on from"
    (call-with-temporary-directory
     (lambda (dir)
       (define rates '(0.5 0.4 0.3 0.2))
       (define (callbacks)
         (list (learning-rate-scheduler rates)
               (early-stopping #:rounds 2 #:save-best? #t)
               (training-checkpoint dir #:interval 1)))
       (define model (apply fit-labeled (callbacks)))
       (define by-matrix
         (train dtrain
                #:params small
                #:rounds 4
                #:evals (list (cons "same" dtrain))
                #:verbose-eval #f
                #:callbacks (list (learning-rate-scheduler rates))))
       (check-equal? (booster-categories model) all-colors)
       (check-equal? (predict model table) (by-codes by-matrix))
       (define saved (build-path dir "model_1.ubj"))
       (check-equal? (booster-categories (load-model saved)) all-colors)
       ;; The scheduler sets the rate after a round, so the third had the second one.
       (define grown
         (fit-labeled #:rounds 2 #:from saved #:eta 0.4 (learning-rate-scheduler '(0.3 0.2))))
       (check-equal? (booster-categories grown) all-colors)
       (check-equal? (predict grown table) (predict model table)))))

  (test-case "training goes on from a table that has other values, in the model's codes"
    (define columns '(("color" "red" "mauve" "red") ("size" 1.0 2.0 3.0)))
    (define few (columns->table columns))
    (define few-labels '(4.0 2.0 1.0))
    (define (continue X #:labels [labels #f] #:unseen-category [unseen-category 'error])
      (train X
             #:labels labels
             #:unseen-category unseen-category
             #:params small
             #:rounds 2
             #:from plain))
    (define coded
      (dmatrix few #:labels few-labels #:categorical all-colors #:unseen-category 'missing))
    (define grown (continue few #:labels few-labels #:unseen-category 'missing))
    (check-equal? (dmatrix->list coded) '((2.0 1.0) (+nan.0 2.0) (2.0 3.0)))
    (check-equal? (booster->model-bytes grown) (booster->model-bytes (continue coded)))
    (check-equal? (predict grown few #:unseen-category 'missing) (predict grown coded)))

  (test-case "a range of rounds, a column of margins and the shape in one prediction"
    (define margins '(1.0 -2.0 0.5 0.0 3.0 1.5 -1.0 0.25 2.0 -0.5 4.0 1.0))
    (define with-margins (columns->table `(("m" ,@margins) ,@toy)))
    (for* ([predict (in-list (list predict inplace-predict))]
           [rounds (in-list '((0 . 2) (1 . 3) (0 . 0)))]
           [output (in-list '(value margin))])
      (define (run X margin validate?)
        (match-define (predictions vector shape)
          (predict plain X
                   #:base-margin margin
                   #:iteration-range rounds
                   #:output output
                   #:as 'predictions
                   #:validate-features? validate?))
        (check-equal? shape '(12))
        (f32vector->list vector))
      (define result (run with-margins "m" #t))
      (check-equal? result (run codes margins #f))
      (check-not-equal? result (run table #f #t))))

  (test-case "contributions of a table with text are those of its codes"
    (define result (predict plain table #:output 'contribs #:iteration-range '(0 . 2)))
    (check-equal? result
                  (predict plain codes #:output 'contribs #:iteration-range '(0 . 2)
                           #:validate-features? #f))
    (check-equal? (map length result) (make-list 12 3))))
