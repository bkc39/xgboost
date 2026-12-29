#lang racket/base

;; Wrong metric functions, callbacks and models to continue are refused by the
;; function the caller used, or by the callback.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           rackunit
           "../main.rkt"
           "fixtures.rkt"
           "refusal.rkt")

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
  (define ys '(1.0 2.0 3.0 4.0))
  (define dm (dmatrix rows #:labels ys))
  (define valid (list (cons "train" dm) (cons "valid" dm)))
  (define model (train dm #:rounds 1 #:verbosity 0))

  (define (train-with #:rounds [rounds 3]
                      #:evals [evals valid]
                      #:metric-fn [metric-fn #f]
                      . callbacks)
    (train dm #:rounds rounds #:evals evals #:metric-fn metric-fn #:callbacks callbacks
           #:verbosity 0 #:verbose-eval #f))

  (define unscored '((disable_default_eval_metric . 1) (verbosity . 0)))

  (define ((always result) . _)
    result)

  (test-case "a metric function needs evaluation sets, and returns names with numbers"
    (for ([evals (in-list '(#f ()))])
      (check-refused 'contract 'train '("#:metric-fn needs" "#:evals")
                     (lambda ()
                       (if evals
                           (train dm #:metric-fn (always '("a" . 1)) #:evals evals)
                           (train dm #:metric-fn (always '("a" . 1)))))))
    (refused contract train ("the #:metric-fn argument of") (train-with #:metric-fn "rmse"))
    (for ([result (in-list '(0.5 "a" () ("a" . "b") ("a" 0.5) (a . 0.5) (("a" . 1.0) ("b" 1.0))))])
      (refused contract train ("the #:metric-fn argument of" "the range of")
               (train-with #:metric-fn (always result)))))

  (test-case "a metric function's names are its own, and do not change"
    (define twice "#:metric-fn returned a metric twice, or one that XGBoost computes")
    (refused read train (twice "metric: \"a\"" "evaluation set: \"train\"")
             (train-with #:metric-fn (always '(("a" . 1) ("b" . 1) ("a" . 2)))))
    (refused read train (twice "metric: \"rmse\"") (train-with #:metric-fn (always '("rmse" . 1))))
    (define ((returning . results) _predictions _dm)
      (define result (car results))
      (set! results (cdr results))
      result)
    (define changed "#:metric-fn, or a callback, changed the metrics after round 0")
    (define a '("a" . 1))
    (define b '("b" . 1))
    (refused read train
             (changed "evaluation set: \"train\"" "round 0: '(\"rmse\" \"a\")"
                      "metrics: '(\"rmse\" \"b\")" "round: 1")
             (train-with #:metric-fn (returning a a b a)))
    (refused read train (changed "evaluation set: \"valid\"" "round: 2")
             (train-with #:metric-fn (returning (list a b) a (list a b) a (list a b) (list a b))))
    (define (add-metric booster round _scores)
      (when (= round 1)
        (booster-set-param! booster 'eval_metric "mae")))
    (define adding (training-callback #:after-iteration add-metric))
    (refused read train (changed "metrics: '(\"rmse\" \"mae\")" "round: 2") (train-with adding))
    (refused read train
             (changed "evaluation set: \"train\"" "round 0: '()" "metrics: '(\"mae\")" "round: 2")
             (train dm #:evals valid #:rounds 3 #:callbacks (list adding) #:params unscored)))

  (test-case "a hook returns a boolean or nothing"
    (refused contract train ("the #:callbacks argument of" "training-callback?")
             (train-with void))
    (for ([result (in-list '(1 "stop" () stop))])
      (refused contract training-callback ("the #:before-iteration argument of" "the range of")
               (train-with (training-callback #:before-iteration (always result))))
      (refused contract training-callback ("the #:after-iteration argument of" "the range of")
               (train-with (training-callback #:after-iteration (always result))))
      (refused contract training-callback ("the #:after-training argument of" "the range of")
               (train-with (training-callback #:after-training (always result)))))
    (refused contract training-callback ("the #:after-training argument of")
             (train-with (training-callback #:after-training (always #t))))
    (refused contract training-callback ("the #:before-iteration argument of")
             (training-callback #:before-iteration (lambda (_model) #f))))

  (test-case "early stopping goes by a set and a metric that are there"
    (define sets "those there are: '(\"train\" \"valid\")")
    (refused read early-stopping ("no evaluation set of this name" "name: \"test\"" sets)
             (train-with (early-stopping #:rounds 1 #:data-name "test")))
    (refused read early-stopping
             ("no metric of this name" "name: \"mae\"" "those there are: '(\"rmse\" \"a\")")
             (train-with #:metric-fn (always '("a" . 1))
                         (early-stopping #:rounds 1 #:metric-name "mae")))
    (define nothing "no metric to go by; training needs evaluation sets and a metric")
    (refused read early-stopping (nothing) (train-with #:evals '() (early-stopping #:rounds 1)))
    (refused read early-stopping (nothing)
             (train dm #:evals valid #:callbacks (list (early-stopping #:rounds 1))
                    #:params unscored))
    (refused contract early-stopping ("the #:rounds argument of") (early-stopping #:rounds 0))
    (for ([min-delta (in-list '(-1 +nan.0 "1"))])
      (refused contract early-stopping ("the #:min-delta argument of")
               (early-stopping #:rounds 1 #:min-delta min-delta))))

  (test-case "the best rounds of a gblinear model cannot be saved, which is said before round 0"
    (define trained 0)
    (define (count-round! . _)
      (set! trained (add1 trained)))
    (refused read early-stopping ("#:save-best?" "gblinear")
             (train dm #:evals valid
                    #:params '((booster . "gblinear") (verbosity . 0))
                    #:callbacks (list (training-callback #:before-iteration count-round!)
                                      (early-stopping #:rounds 1 #:save-best? #t))))
    (unless (zero? trained)
      (error "a round was run")))

  (test-case "there is a learning rate for every round"
    (refused read learning-rate-scheduler ("no rate for this round" "round: 2" "rates: 2")
             (train-with (learning-rate-scheduler '(0.5 0.25))))
    (refused contract learning-rate-scheduler ("expected a procedure or a list of rates")
             (learning-rate-scheduler 0.5)))

  (test-case "a learning rate is a finite number from 0"
    (for ([rate (in-list '(-1 +inf.0 +nan.0 1e39 "0.5" #f))])
      (define of-round-1 (format "the rate of round 1, ~s, is not a finite number >= 0" rate))
      (refused contract learning-rate-scheduler (of-round-1)
               (learning-rate-scheduler (list 0.5 rate 0.5)))
      (refused contract learning-rate-scheduler (of-round-1 "the rate result of")
               (train-with (learning-rate-scheduler (lambda (round) (if (= round 1) rate 0.5))))))
    (define largest 3.4028234663852886e38)
    (for ([rate (in-list (list 0 1/3 largest))])
      (check-equal? (booster-boosted-rounds
                     (train-with (learning-rate-scheduler (list 0.5 0.5 rate))))
                    3)))

  (test-case "the directory of checkpoints is there before round 0"
    (define (never . _)
      (error "a round was run"))
    (call-with-temporary-directory
     (lambda (dir)
       (define missing (build-path dir "missing"))
       (refused read training-checkpoint ("the directory does not exist" (path->string missing))
                (train-with (training-callback #:before-iteration never)
                            (training-checkpoint missing)))))
    (refused contract training-checkpoint ("the #:interval argument of")
             (training-checkpoint "." #:interval 0)))

  (test-case "a checkpoint's name is no path"
    (define argument "the #:name argument of")
    (for ([name (in-list '("/tmp/model" "runs/model" "runs/" "../model"))])
      (refused contract training-checkpoint (argument "the name of a checkpoint is not a path")
               (training-checkpoint "." #:name name)))
    (for ([name (in-list '("a\0b" model))])
      (refused contract training-checkpoint (argument "expected a string without a NUL")
               (training-checkpoint "." #:name name)))
    (for ([name (in-list '("" "." ".." "run 1.5" "Prüfung"))])
      (check-pred training-callback? (training-checkpoint "." #:name name))))

  (define not-a-model "#:from is not a model that training can continue")

  ;; A name as long as no memory is.
  (define endless #"{L\177\377\377\377\377\377\377\377")

  (define (continue from [X dm])
    (train X #:rounds 1 #:from from #:verbosity 0))

  (test-case "training continues only from a model, or a new booster"
    (refused contract train ("the #:from argument of") (continue 5))
    (check-equal? (predict (continue (booster)) dm) (predict (train dm #:rounds 1 #:verbosity 0) dm))
    (refused read train (not-a-model "from: #\"\"") (continue #""))
    (refused read train (not-a-model) (continue (booster->bytes model)))
    (refused read train (not-a-model "reason: " "Unknown construct") (continue (make-bytes 200 97)))
    (refused read train (not-a-model "reason: the bytes are not a model") (continue endless))
    (refused read train (not-a-model "Unknown construct") (continue #"not a model"))
    (refused read train (not-a-model #rx"reason:[^:]*Expecting: \"L\".*[~^]$")
             (continue (bytes-append #"{r" (bytes 255 254) #"model")))
    (call-with-temporary-directory
     (lambda (dir)
       (define missing (build-path dir "missing.ubj"))
       (refused read train (not-a-model "missing.ubj" "No such file") (continue missing))
       (define broken (build-path dir "broken.json"))
       (put! "{\"learner\":" broken)
       (refused read train (not-a-model "broken.json") (continue broken))
       (define garbage (build-path dir "garbage"))
       (put! (make-string 200 #\a) garbage)
       (refused read train (not-a-model "garbage" "Invalid model format")
                (continue garbage)))))

  (test-case "training continues with the model's kind of booster"
    (define (params booster)
      `((booster . ,booster) (verbosity . 0)))
    (define (model-of booster)
      (train dm #:rounds 2 #:params (params booster)))
    (define kinds '("gbtree" "dart" "gblinear"))
    (define (saved-kind booster)
      (if (equal? booster "gblinear") "gblinear" "gbtree"))
    (define dropped "#:from has rounds of another kind of booster, which would be dropped")
    (call-with-temporary-directory
     (lambda (dir)
       (for ([kind (in-list kinds)])
         (define earlier (model-of kind))
         (define file (build-path dir (string-append kind ".ubj")))
         (save-model earlier file)
         (for* ([from (in-list (list earlier (booster->model-bytes earlier) file))]
                [new-kind (in-list kinds)])
           (define (attempt)
             (train dm #:rounds 1 #:from from #:params (params new-kind)))
           (if (equal? (saved-kind kind) (saved-kind new-kind))
               (check-equal? (booster-boosted-rounds (attempt)) 3)
               (check-refused 'read 'train
                              (list dropped
                                    (format "of #:from: ~s" (saved-kind kind))
                                    (format "of the parameters: ~s" (saved-kind new-kind))
                                    "rounds of #:from: 2")
                              attempt))))))
    (define unboosted (train dm #:rounds 0 #:verbosity 0))
    (check-equal? (booster-boosted-rounds
                   (train dm #:rounds 1 #:from unboosted #:params (params "dart")))
                  1))

  (test-case "training continues with the model's features"
    (define not-the-width "does not have the model's number of features")
    (define not-the-names "does not have the model's feature names")
    (for ([from (in-list (list model (booster->model-bytes model)))])
      (refused read train ("X" not-the-width "features: 2" "columns: 1")
               (continue from (dmatrix '((1.0) (2.0)) #:labels '(1 2))))
      (refused read train ("X" not-the-width "features: 2" "columns: 3")
               (continue from (dmatrix '((1.0 2.0 3.0)) #:labels '(1)))))
    (define (named names)
      (dmatrix rows #:labels ys #:feature-names names))
    (define named-model (train (named '("a" "b")) #:rounds 1 #:verbosity 0))
    (for ([from (in-list (list named-model (booster->model-bytes named-model)))])
      (refused read train ("X" not-the-names "missing: '(\"b\")" "unexpected: '(\"c\")")
               (continue from (named '("a" "c"))))
      (refused read train ("X" not-the-names "expected: '(\"a\" \"b\")") (continue from dm))
      (refused read train ("#:evals" not-the-names "evaluation set: \"valid\"")
               (train (named '("a" "b")) #:rounds 1 #:from from #:verbosity 0
                      #:evals (list (cons "valid" dm)))))))
