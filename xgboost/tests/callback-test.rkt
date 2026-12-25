#lang racket/base

;; Metric functions, callbacks, and training that continues from a model.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/dict dict-keys dict-ref dict-set in-dict)
           (only-in racket/file file->bytes)
           (only-in racket/list drop drop-right first last make-list take)
           (only-in racket/match match-define)
           (only-in racket/path file-name-from-path)
           (only-in racket/port with-output-to-string)
           (only-in racket/string string-split)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "fixtures.rkt"
           "python-fixture.rkt")

  (define regression (read-fixture "regression"))
  (define evals (fixture->evals regression))
  (define dtrain (dict-ref evals "train"))
  (define deval (dict-ref evals "eval"))
  (define params (dict-set (fixture-params regression) 'verbosity 0))

  (define fit
    (make-keyword-procedure
     (lambda (kws args)
       (define defaults (hash '#:evals evals '#:params params '#:verbose-eval #f))
       (define given (for/fold ([all defaults]) ([kw (in-list kws)] [arg (in-list args)])
                       (hash-set all kw arg)))
       (define ordered (sort (hash-keys given) keyword<?))
       (keyword-apply train ordered (map (lambda (kw) (hash-ref given kw)) ordered)
                      (list dtrain)))))

  (define (scores-of model set metric)
    (~> model booster-eval-history (dict-ref set) (dict-ref metric)))

  (define (map-scores proc history)
    (for/list ([(set metrics) (in-dict history)])
      (cons set
            (for/list ([(metric scores) (in-dict metrics)])
              (cons metric (proc scores))))))

  (define (predictions model dm)
    (predict model dm #:as 'f32vector))

  (define (check-same-model a b)
    (check-equal? (booster->model-bytes a) (booster->model-bytes b)))

  ;; Continuing.

  (define (model-sources model dir)
    (define (saved name)
      (define file (build-path dir name))
      (save-model model file)
      file)
    (list (cons "a booster" model)
          (cons "a JSON file" (saved "model.json"))
          (cons "a UBJSON file" (path->string (saved "model.ubj")))
          (cons "JSON bytes" (booster->model-bytes model #:format "json"))
          (cons "UBJSON bytes" (booster->model-bytes model))))

  (define (check-continues name objective-fn)
    (define fixture (read-fixture name))
    (define evals (fixture->evals fixture))
    (define (fit rounds from)
      (train (dict-ref evals "train")
             #:params (fixture-params fixture)
             #:evals evals
             #:rounds rounds
             #:objective-fn objective-fn
             #:from from
             #:verbose-eval #f))
    (define whole (fit 12 #f))
    (define half (fit 6 #f))
    (define snapshot (booster->bytes half))
    (call-with-temporary-directory
     (lambda (dir)
       (for ([(source from) (in-dict (model-sources half dir))])
         (with-check-info (['fixture name] ['source source] ['objective-fn objective-fn])
           (define continued (fit 6 from))
           (check-equal? (booster-boosted-rounds continued) 12)
           (check-same-model continued whole)
           (check-equal? (predict continued (dict-ref evals "eval"))
                         (predict whole (dict-ref evals "eval")))
           (check-equal? (booster-eval-history continued)
                         (map-scores (lambda (scores) (drop scores 6))
                                     (booster-eval-history whole)))))))
    (check-equal? (booster-boosted-rounds half) 6)
    (check-equal? (booster->bytes half) snapshot))

  (test-case "6 rounds and 6 more are 12, and the first model does not change"
    (for ([name (in-list fixture-names)])
      (check-continues name #f))
    (check-continues "binary" logistic-loss))

  (test-case "a file does without the parameters, a booster has them"
    (define half (fit #:rounds 2))
    (define (continue from)
      (train dtrain #:rounds 2 #:evals evals #:from from #:verbose-eval #f #:verbosity 0))
    (check-same-model (continue half) (fit #:rounds 4))
    (check-equal? (~> half continue booster-eval-history (dict-ref "eval") dict-keys)
                  '("mae" "rmse"))
    (define from-bytes (continue (booster->model-bytes half)))
    (check-not-equal? (predict from-bytes deval) (predict (fit #:rounds 4) deval))
    (check-equal? (~> from-bytes booster-eval-history (dict-ref "eval") dict-keys) '("rmse")))

  (test-case "new parameters apply to the new rounds, and new metrics come after the old"
    (define half (fit #:rounds 2))
    (define continued (train dtrain #:rounds 1 #:evals evals #:from half #:max-depth 1 #:verbosity 0
                             #:eval-metric '("mape" "mae") #:verbose-eval #f))
    (define (leaves tree)
      (~> (regexp-match* #rx"leaf=" tree) length))
    (check-equal? (map leaves (booster-dump continued))
                  (append (map leaves (booster-dump half)) '(2)))
    (check-equal? (~> continued booster-eval-history (dict-ref "eval") dict-keys)
                  '("mae" "rmse" "mape")))

  (test-case "with no more rounds the model is a copy"
    (define half (fit #:rounds 2))
    (define copy (fit #:rounds 0 #:from half))
    (check-false (eq? copy half))
    (check-same-model copy half)
    (check-equal? (booster-eval-history copy) '())
    (check-equal? (booster-cache copy) (list dtrain dtrain deval)))

  (test-case "a file is found from the current directory"
    (define half (fit #:rounds 2))
    (call-with-temporary-directory
     (lambda (dir)
       (save-model half (build-path dir "half.ubj"))
       (parameterize ([current-directory dir])
         (check-same-model (fit #:rounds 2 #:from "half.ubj") (fit #:rounds 4))))))

  (test-case "the best round counts the earlier rounds"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 3))
    (define best (booster-best-iteration stopped))
    (define rounds (booster-boosted-rounds stopped))
    (define continued (fit #:rounds 2 #:from stopped))
    (check-equal? (booster-best-iteration continued) best)
    (check-eqv? (booster-best-score continued) (booster-best-score stopped))
    ;; The first new round is the best so far, though an earlier one was better.
    (define again (fit #:rounds 200 #:from stopped #:early-stopping-rounds 1))
    (define again-best (booster-best-iteration again))
    (define scores (scores-of again "eval" "rmse"))
    (check-true (>= again-best rounds))
    (check-equal? (booster-boosted-rounds again) (+ rounds (length scores)))
    (check-eqv? (booster-best-score again) (list-ref scores (- again-best rounds)))
    (check-equal? (predict again deval #:iteration-end 'best)
                  (predict (booster-slice again 0 (add1 again-best)) deval)))

  (test-case "rounds are counted from 0, and printed so"
    (define half (fit #:rounds 2))
    (define rounds '())
    (define (note-round! _model round _history)
      (set! rounds (cons round rounds)))
    (define lines
      (~> (with-output-to-string
            (lambda ()
              (fit #:rounds 3 #:from half #:verbose-eval #t
                   #:callbacks (list (training-callback #:after-iteration note-round!)))))
          (string-split "\n")))
    (check-equal? (reverse rounds) '(0 1 2))
    (check-equal? (for/list ([line (in-list lines)]) (first (string-split line "\t")))
                  '("[0]" "[1]" "[2]")))

  (test-case "a model without feature names takes them from the data, and keeps its own"
    (define rows (for/list ([i (in-range 20)]) (list (modulo (* i 7) 20) (modulo i 3))))
    (define labels (map first rows))
    (define unnamed (train rows #:labels labels #:rounds 1 #:verbosity 0))
    (define named (dmatrix rows #:labels labels #:feature-names '("a" "b")))
    (define continued (train named #:rounds 1 #:from unnamed #:verbosity 0))
    (check-equal? (booster-feature-names continued) '("a" "b"))
    (check-equal? (booster-feature-names unnamed) '())
    (define from-bytes
      (train named #:rounds 1 #:from (booster->model-bytes continued) #:verbosity 0))
    (check-equal? (booster-feature-names from-bytes) '("a" "b"))
    (check-equal? (booster-boosted-rounds from-bytes) 3))

  (test-case "a gblinear model continues, and 'best is its last round only"
    (define linear '((booster . "gblinear") (updater . "coord_descent") (verbosity . 0)))
    (define half (fit #:rounds 3 #:params linear))
    (define continued
      (fit #:rounds 3 #:from half #:params linear #:early-stopping-rounds 3))
    (check-equal? (booster-boosted-rounds continued) 6)
    (check-equal? (predict continued deval) (predict (fit #:rounds 6 #:params linear) deval))
    (check-equal? (booster-best-iteration continued) 5)
    (check-equal? (predict continued deval #:iteration-end 'best) (predict continued deval))
    (define worsening
      (fit #:rounds 3 #:from half #:params linear #:early-stopping-rounds 2 #:maximize? #t))
    (check-equal? (booster-best-iteration worsening) 3)
    (check-exn #rx"a gblinear model has only its last round, 5, and its best is 3"
               (lambda () (predict worsening deval #:iteration-end 'best))))

  ;; An objective function.

  (test-case "an objective function sees the margins that the trees of a dart round are added to"
    (define dart
      '((booster . "dart") (rate_drop . 0.5) (one_drop . 1) (base_score . 0.5) (max_depth . 2)
        (verbosity . 0)))
    (define (squared-error margins dm)
      (values (map - (f32vector->list margins) (dmatrix-label dm))
              (make-list (dmatrix-rows dm) 1.0)))
    (define (dart-predictions objective-fn)
      (predict (fit #:rounds 10 #:params dart #:objective-fn objective-fn) deval))
    (check-false (python-difference "dart" (dart-predictions #f) (dart-predictions squared-error)
                                    #:tolerance 1e-5)))

  ;; Metric functions.

  (define (check-metric-input fixture-name objective-fn output)
    (define fixture (read-fixture fixture-name))
    (define evals (fixture->evals fixture))
    (define seen (make-hasheq))
    (define (metric predictions dm)
      (hash-set! seen dm predictions)
      (cons "none" 0))
    (define (check-seen model _round _history)
      (for ([dm (in-list (map cdr evals))])
        (check-equal? (f32vector->list (hash-ref seen dm)) (predict model dm #:output output))))
    (train (dict-ref evals "train")
           #:params (fixture-params fixture)
           #:rounds 3
           #:evals evals
           #:objective-fn objective-fn
           #:metric-fn metric
           #:callbacks (list (training-callback #:after-iteration check-seen))
           #:verbose-eval #f)
    (for/list ([dm (in-list (map cdr evals))])
      (/ (f32vector-length (hash-ref seen dm)) (dmatrix-rows dm))))

  (test-case "a metric function gets the predictions, or margins with an objective function"
    (check-equal? (check-metric-input "regression" #f 'value) '(1 1))
    (check-equal? (check-metric-input "binary" #f 'value) '(1 1))
    (check-equal? (check-metric-input "binary" logistic-loss 'margin) '(1 1))
    (check-equal? (check-metric-input "multiclass-softprob" #f 'value) '(3 3))
    (check-equal? (check-metric-input "multiclass-softmax" #f 'value) '(1 1)))

  (test-case "the scores of a metric function come after XGBoost's, as flonums"
    (define (metrics-with metric-fn params)
      (~> (fit #:rounds 2 #:params params #:metric-fn metric-fn) booster-eval-history))
    (define (pair _predictions _dm)
      (cons "third" 1/3))
    (define (several _predictions dm)
      (list (cons "rows" (dmatrix-rows dm)) (cons "nothing" +nan.0) (cons "all" -inf.0)))
    (define third '("third" 0.3333333333333333 0.3333333333333333))
    (define history (metrics-with pair params))
    (check-equal? (dict-keys (dict-ref history "train")) '("mae" "rmse" "third"))
    (check-equal? (last (dict-ref history "eval")) third)
    (check-equal? (metrics-with pair '((disable_default_eval_metric . 1) (verbosity . 0)))
                  (list (list "train" third) (list "eval" third)))
    (check-equal? (metrics-with several '((disable_default_eval_metric . 1) (verbosity . 0)))
                  '(("train" ("rows" 240.0 240.0) ("nothing" +nan.0 +nan.0) ("all" -inf.0 -inf.0))
                    ("eval" ("rows" 80.0 80.0) ("nothing" +nan.0 +nan.0) ("all" -inf.0 -inf.0)))))

  (test-case "scripted scores of a metric function stop where Python's do"
    (define unscored '((disable_default_eval_metric . 1) (verbosity . 0)))
    (for ([sequence (in-list (fixture-ref (read-fixture "other/stopping") 'sequences))])
      (match-define (list metric maximize? patience min-delta scores rounds best-round best-score)
        sequence)
      (define (stop-with callbacks patience)
        (define left scores)
        (define (metric-fn _predictions _dm)
          (match-define (cons score later) left)
          (set! left later)
          (cons metric score))
        (define model
          (train dtrain
                 #:rounds (length scores)
                 #:params unscored
                 #:evals (list (cons "valid" deval))
                 #:metric-fn metric-fn
                 #:callbacks callbacks
                 #:early-stopping-rounds patience
                 #:maximize? maximize?
                 #:verbose-eval #f))
        (check-equal? (booster-boosted-rounds model) rounds)
        (check-equal? (booster-best-iteration model) best-round)
        (check-equal? (booster-best-score model) best-score)
        (check-equal? (scores-of model "valid" metric) (take scores rounds)))
      (with-check-info (['sequence sequence])
        (stop-with (list (early-stopping #:rounds patience #:maximize? maximize?
                                         #:min-delta min-delta))
                   #f)
        (when (zero? min-delta)
          (stop-with '() patience)))))

  ;; Callbacks.

  ;; What happens in 3 rounds, in order: the hooks of the callbacks, and the round
  ;; itself as its gradient and its metric, for one set.
  (define (events-with names #:stop-in [stopping '(#f #f #f)])
    (define events '())
    (define (note! . event)
      (set! events (cons event events)))
    (define ((hook name kind) _model round _history)
      (note! name kind round)
      (equal? (list name kind round) stopping))
    (define (recorder name)
      (training-callback #:before-training (lambda (_model) (note! name 'before-training))
                         #:before-iteration (hook name 'before)
                         #:after-iteration (hook name 'after)
                         #:after-training (lambda (_model) (note! name 'after-training))))
    (define (noted-objective margins dm)
      (note! 'update)
      (values (map - (f32vector->list margins) (dmatrix-label dm))
              (make-list (dmatrix-rows dm) 1.0)))
    (define (noted-metric _predictions _dm)
      (note! 'score)
      (cons "none" 0.0))
    (define model
      (fit #:rounds 3
           #:evals (list (cons "eval" deval))
           #:objective-fn noted-objective
           #:metric-fn noted-metric
           #:callbacks (map recorder names)))
    (values (reverse events) (booster-boosted-rounds model)))

  (define (check-events names stopping rounds expected)
    (define-values (events boosted) (events-with names #:stop-in stopping))
    (check-equal? events expected)
    (check-equal? boosted rounds))

  (define (round-events names round)
    (append (for/list ([name (in-list names)]) (list name 'before round))
            '((update) (score))
            (for/list ([name (in-list names)]) (list name 'after round))))

  (test-case "hooks run in the order of the callbacks, around the round"
    (for ([names (in-list '((one) (one two)))])
      (define (all kind)
        (for/list ([name (in-list names)]) (list name kind)))
      (check-events names #f 3
                    (append (all 'before-training)
                            (round-events names 0)
                            (round-events names 1)
                            (round-events names 2)
                            (all 'after-training)))
      (check-events names '(one after 1) 2
                    (append (all 'before-training)
                            (round-events names 0)
                            (round-events names 1)
                            (all 'after-training)))
      (check-events names '(one before 1) 1
                    (append (all 'before-training)
                            (round-events names 0)
                            (for/list ([name (in-list names)]) (list name 'before 1))
                            (all 'after-training)))))

  (test-case "a hook that stops before round 0 leaves the model without rounds or history"
    (define never (training-callback #:before-iteration (lambda (_model _round _history) #t)))
    (define model (fit #:rounds 3 #:callbacks (list never)))
    (check-equal? (booster-boosted-rounds model) 0)
    (check-equal? (booster-eval-history model) '())
    (check-equal? (booster-boosted-rounds (fit #:rounds 3 #:evals '() #:callbacks (list never))) 0))

  (test-case "only #t stops: a hook that prints, or returns #f, does not"
    (define printing
      (training-callback #:before-iteration (lambda (_model _round _history) (printf "before\n"))
                         #:after-iteration (lambda (_model round _history) (printf "~a\n" round))))
    (define declining
      (training-callback #:before-iteration (lambda _ #f) #:after-iteration (lambda _ #f)))
    (define printed (open-output-string))
    (define model
      (parameterize ([current-output-port printed])
        (fit #:rounds 2 #:callbacks (list printing declining))))
    (check-equal? (booster-boosted-rounds model) 2)
    (check-equal? (get-output-string printed) "before\n0\nbefore\n1\n"))

  (test-case "a callback without hooks changes nothing, and before-training may return anything"
    (define silent (fit #:rounds 2))
    (for ([callback (in-list (list (training-callback)
                                   (training-callback #:before-training (lambda (_model) 'any))
                                   (training-callback
                                    #:before-training (lambda (_model) (values 1 2)))))])
      (check-pred training-callback? callback)
      (check-same-model (fit #:rounds 2 #:callbacks (list callback)) silent))
    (check-false (training-callback? void)))

  (test-case "a hook sees the scores so far, the oldest first"
    (define before '())
    (define after '())
    (define (shared-history _model _round history)
      (check-eq? history (first after)))
    (define model
      (fit #:rounds 4
           #:callbacks
           (list (training-callback
                  #:before-iteration
                  (lambda (_model _round history) (set! before (cons history before)))
                  #:after-iteration
                  (lambda (_model _round history) (set! after (cons history after))))
                 (training-callback #:after-iteration shared-history))))
    (define history (booster-eval-history model))
    (define (first-rounds n)
      (map-scores (lambda (scores) (take scores n)) history))
    (check-equal? (reverse after) (map first-rounds '(1 2 3 4)))
    (check-equal? (reverse before) (cons '() (map first-rounds '(1 2 3)))))

  (test-case "a hook gets the model as it is, and may set its parameters"
    (define seen '())
    (define (look model round _history)
      (set! seen (cons (list (booster-boosted-rounds model) round) seen)))
    (define shallow
      (training-callback #:before-iteration
                         (lambda (model round _history)
                           (when (= round 1)
                             (booster-set-param! model 'max-depth 1)))))
    (define model
      (fit #:rounds 2
           #:callbacks (list (training-callback #:before-iteration look #:after-iteration look)
                             shallow)))
    (check-equal? (reverse seen) '((0 0) (1 0) (1 1) (2 1)))
    (check-equal? (for/list ([tree (in-list (booster-dump model))])
                    (length (regexp-match* #rx"leaf=" tree)))
                  '(4 2)))

  (test-case "after-training may replace the model, which keeps the history"
    (define finished '())
    (define (note-finished! model)
      (set! finished (cons (booster-boosted-rounds model) finished)))
    (define (keep-first-two model)
      (booster-slice model 0 2))
    (define model
      (fit #:rounds 4
           #:callbacks (list (training-callback #:after-training note-finished!)
                             (training-callback #:after-training keep-first-two)
                             (training-callback #:after-training note-finished!))))
    (check-equal? (reverse finished) '(4 2))
    (check-equal? (booster-boosted-rounds model) 2)
    (check-equal? (booster-eval-history model) (booster-eval-history (fit #:rounds 4))))

  (test-case "an exception, a break or an escape in a hook ends the training"
    (define reference (predictions (fit #:rounds 3) deval))
    (define (escaping-train leave place)
      (define later '())
      (define ((leaving kind) . _)
        (if (eq? kind place) (leave) (void)))
      (define ((note kind) . _)
        (set! later (cons kind later))
        (void))
      (define (hooks make)
        (training-callback #:before-training (make 'before-training)
                           #:before-iteration (make 'before-iteration)
                           #:after-iteration (make 'after-iteration)
                           #:after-training (make 'after-training)))
      (define (metric-fn . _)
        (when (eq? place 'metric)
          (leave))
        (cons "none" 0.0))
      (fit #:rounds 3 #:metric-fn metric-fn #:callbacks (list (hooks leaving) (hooks note)))
      'finished)
    (define places '(before-training before-iteration after-iteration after-training metric))
    (define notes-before-leaving
      '((before-training)
        (before-iteration before-training)
        (after-iteration before-iteration before-training)))
    (for ([place (in-list places)])
      (with-check-info (['place place])
        (check-equal? (with-handlers ([symbol? values])
                        (escaping-train (lambda () (raise 'raised)) place))
                      'raised)
        (check-exn exn:break?
                   (lambda ()
                     (escaping-train (lambda ()
                                       (break-thread (current-thread))
                                       (sync never-evt))
                                     place)))
        (check-equal? (let/ec escape
                        (escaping-train (lambda () (escape 'escaped)) place))
                      'escaped)
        (check-equal? (f32vector->list (predictions (fit #:rounds 3) deval))
                      (f32vector->list reference)))))

  ;; The callbacks that come with the package.

  (test-case "early-stopping as a callback is #:early-stopping-rounds"
    (define by-option (fit #:rounds 200 #:early-stopping-rounds 5))
    (define by-callback (fit #:rounds 200 #:callbacks (list (early-stopping #:rounds 5))))
    (check-same-model by-callback by-option)
    (check-equal? (booster-eval-history by-callback) (booster-eval-history by-option))
    (check-equal? (booster-best-iteration by-callback) (booster-best-iteration by-option))
    (check-equal? (booster-best-score by-callback) (booster-best-score by-option)))

  (test-case "early stopping goes by the set and the metric it is given"
    (define (best-with . arguments)
      (define model
        (fit #:rounds 12 #:callbacks (list (apply by arguments))))
      (values (booster-best-iteration model) (booster-best-score model) model))
    (define (by data-name metric-name)
      (early-stopping #:rounds 100 #:data-name data-name #:metric-name metric-name))
    (for* ([set (in-list '("train" "eval" #f))]
           [metric (in-list '("mae" "rmse" #f))])
      (define-values (round score model) (best-with set metric))
      (define scores (scores-of model (or set "eval") (or metric "rmse")))
      (check-eqv? score (apply min scores))
      (check-eqv? (list-ref scores round) score)))

  (test-case "#:save-best? returns the rounds up to the best"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (define best (booster-best-iteration stopped))
    (for ([from (in-list (list #f (fit #:rounds 4)))])
      (define saved
        (fit #:rounds 200 #:from from #:callbacks (list (early-stopping #:rounds 5 #:save-best? #t))))
      (define kept (booster-slice stopped 0 (add1 best)))
      (check-equal? (booster-boosted-rounds saved) (add1 best))
      (check-equal? (booster-best-iteration saved) best)
      (check-equal? (booster-best-score saved) (booster-best-score stopped))
      (check-equal? (predict saved deval) (predict kept deval))
      (check-equal? (predict saved deval #:iteration-end 'best) (predict saved deval))
      (check-equal? (booster-dump saved) (booster-dump kept))
      (check-equal? (booster-eval-history saved)
                    (map-scores (lambda (scores) (if from (drop scores 4) scores))
                                (booster-eval-history stopped)))
      (check-equal? (booster-cache saved) '())))

  (test-case "without a round there is no best one to save"
    (define saving (early-stopping #:rounds 2 #:save-best? #t))
    (define model (fit #:rounds 0 #:callbacks (list saving)))
    (check-equal? (booster-boosted-rounds model) 0)
    (check-false (booster-best-iteration model)))

  (test-case "a learning rate takes effect in the next round"
    (define rates '(0.5 0.25 0.125 1/16))
    (define (fit-with rates rounds)
      (fit #:rounds rounds #:callbacks (list (learning-rate-scheduler rates))))
    (define by-list (fit-with rates 4))
    (check-same-model by-list (fit-with (lambda (round) (list-ref rates round)) 4))
    (check-same-model by-list (fit-with (append rates '(0.1 0.1)) 4))
    (define by-hand
      (for/fold ([model (fit #:rounds 1)]) ([rate (in-list '(0.5 0.25 0.125))])
        (fit #:rounds 1 #:from model #:eta rate)))
    (check-same-model by-list by-hand)
    ;; A hook before the round sets the rate of the round itself.
    (define (set-rate model round _history)
      (booster-set-param! model 'eta (list-ref rates round)))
    (define at-once
      (fit #:rounds 4 #:callbacks (list (training-callback #:before-iteration set-rate))))
    (check-same-model at-once (fit #:rounds 4 #:params (dict-set params 'eta 0.5)
                                   #:callbacks (list (learning-rate-scheduler
                                                      '(0.25 0.125 1/16 1))))))

  (define (files dir)
    (map path->string (directory-list dir)))

  (test-case "a checkpoint is written every so many rounds, and continues"
    (define whole (fit #:rounds 7))
    (call-with-temporary-directory
     (lambda (dir)
       (define checkpointing (training-checkpoint dir #:interval 2))
       (check-same-model (fit #:rounds 7 #:callbacks (list checkpointing)) whole)
       (check-equal? (files dir) '("model_2.ubj" "model_4.ubj" "model_6.ubj"))
       (for ([(name rounds) (in-dict '(("model_2.ubj" . 3) ("model_4.ubj" . 5) ("model_6.ubj" . 7)))])
         (define file (build-path dir name))
         (check-equal? (booster-boosted-rounds (load-model file)) rounds)
         (check-equal? (file->bytes file) (booster->model-bytes (fit #:rounds rounds)))
         (check-same-model (fit #:rounds (- 7 rounds) #:from file) whole)))))

  (test-case "a checkpoint's name counts the earlier rounds"
    (call-with-temporary-directory
     (lambda (dir)
       (define checkpointing (training-checkpoint dir #:name "run-1" #:interval 1))
       (fit #:rounds 3 #:from (fit #:rounds 4) #:callbacks (list checkpointing))
       (check-equal? (files dir) '("run-1_5.ubj" "run-1_6.ubj"))
       (check-equal? (booster-boosted-rounds (load-model (build-path dir "run-1_6.ubj"))) 7))))

  (test-case "checkpoints go to the directory that is current when training starts"
    (define checkpointing (training-checkpoint "out" #:interval 1))
    (call-with-temporary-directory
     (lambda (dir)
       (define (leave-directory _model _round _history)
         (current-directory (find-system-path 'temp-dir))
         (void))
       (make-directory (build-path dir "out"))
       (parameterize ([current-directory dir])
         (fit #:rounds 3
              #:callbacks (list (training-callback #:before-iteration leave-directory)
                                checkpointing)))
       (check-equal? (files (build-path dir "out")) '("model_1.ubj" "model_2.ubj")))))

  (test-case "a checkpoint that cannot be written leaves the older file whole"
    (call-with-temporary-directory
     (lambda (dir)
       (define checkpointing (training-checkpoint dir #:interval 1))
       (fit #:rounds 2 #:callbacks (list checkpointing))
       (define file (build-path dir "model_1.ubj"))
       (define older (file->bytes file))
       (define (deny _who path access)
         (when (and path (memq 'write access) (regexp-match? #rx"^rkt" (path->string (file-name-from-path path))))
           (raise 'denied)))
       (check-equal? (with-handlers ([symbol? values])
                       (parameterize ([current-security-guard
                                       (make-security-guard (current-security-guard) deny void)])
                         (fit #:rounds 2 #:eta 0.9 #:callbacks (list checkpointing))))
                     'denied)
       (check-equal? (file->bytes file) older))))

  (test-case "a callback starts anew with each training"
    (define (check-reusable callback)
      (define (fit-with callback from)
        (fit #:rounds 8 #:from from #:callbacks (list callback)))
      (define first-model (fit-with callback #f))
      (fit-with callback (fit #:rounds 3))
      (define again (fit-with callback #f))
      (check-same-model again first-model)
      (check-equal? (booster-best-iteration again) (booster-best-iteration first-model))
      (check-equal? (booster-best-score again) (booster-best-score first-model)))
    (check-reusable (early-stopping #:rounds 2 #:maximize? #t))
    (check-reusable (early-stopping #:rounds 2 #:save-best? #t))
    (check-reusable (learning-rate-scheduler (lambda (round) (/ 1.0 (+ 2 round)))))
    (call-with-temporary-directory
     (lambda (dir)
       (check-reusable (training-checkpoint dir #:interval 3))
       (check-equal? (files dir)
                     '("model_3.ubj" "model_6.ubj" "model_9.ubj")))))

  (test-case "the examples of the reference and the guide"
    (define (mean-bias predictions dm)
      (define errors (map - (f32vector->list predictions) (dmatrix-label dm)))
      (cons "bias" (/ (apply + errors) (length errors))))
    (define biased (fit #:rounds 3 #:metric-fn mean-bias))
    (check-= (last (scores-of biased "train" "bias")) 0 0.1)

    (define binary (read-fixture "binary"))
    (define binary-evals (fixture->evals binary))
    (define (accuracy predictions dm)
      (define right
        (for/sum ([p (in-list (f32vector->list predictions))]
                  [label (in-list (dmatrix-label dm))])
          (if (= label (if (> p 0.5) 1 0)) 1 0)))
      (cons "accuracy" (/ right (dmatrix-rows dm))))
    (define accurate
      (train (dict-ref binary-evals "train")
             #:objective "binary:logistic"
             #:rounds 1000
             #:evals (list (assoc "eval" binary-evals))
             #:metric-fn accuracy
             #:early-stopping-rounds 20
             #:maximize? #t
             #:verbose-eval #f
             #:verbosity 0))
    (check-equal? (booster-best-score accurate)
                  (apply max (scores-of accurate "eval" "accuracy")))

    (define (rate round)
      (* 0.3 (expt 0.99 round)))
    (define (set-rate model round _history)
      (booster-set-param! model 'eta (rate round)))
    (define late (fit #:rounds 5 #:callbacks (list (learning-rate-scheduler rate))))
    (define at-once
      (fit #:rounds 5 #:callbacks (list (training-callback #:before-iteration set-rate))))
    (check-not-equal? (predict late deval) (predict at-once deval))

    (define own
      (training-callback
       #:after-iteration
       (lambda (_model _round history)
         (< (last (dict-ref (dict-ref history "eval") "rmse")) 1.2))))
    (define model (fit #:rounds 200 #:callbacks (list own)))
    (define scores (scores-of model "eval" "rmse"))
    (check-true (< (last scores) 1.2))
    (check-true (andmap (lambda (score) (>= score 1.2)) (drop-right scores 1)))))
