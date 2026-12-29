#lang racket/base

;; Metric functions, and the margins of objective functions.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list f32vector-length)
           (only-in racket/dict dict-keys dict-ref)
           (only-in racket/list flatten last make-list take)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "python-fixture.rkt"
           "regression-fit.rkt")

  (define (squared-error margins dm)
    (values (map - (f32vector->list margins) (dmatrix-label dm))
            (make-list (dmatrix-rows dm) 1.0)))

  (test-case "an objective function sees the margins that the trees of a dart round are added to"
    (define dart
      '((booster . "dart") (rate_drop . 0.5) (one_drop . 1) (base_score . 0.5) (max_depth . 2)
        (verbosity . 0)))
    (define (dart-predictions objective-fn)
      (predict (fit #:rounds 10 #:params dart #:objective-fn objective-fn) deval))
    (check-false (python-difference "dart" (dart-predictions #f) (dart-predictions squared-error)
                                    #:tolerance 1e-5)))

  (test-case "metrics and hooks between dart rounds leave the trees that an objective fits"
    (define dart
      '((booster . "dart") (rate_drop . 0.5) (one_drop . 1) (objective . "reg:squarederror")
        (base_score . 0.5) (max_depth . 2) (verbosity . 0)))
    (define (highest predictions _dm)
      (cons "highest" (apply max (f32vector->list predictions))))
    (define (predict-other model . _)
      (when (positive? (booster-boosted-rounds model))
        (void (predict model deval))))
    (define predicting
      (training-callback #:before-iteration predict-other #:after-iteration predict-other))
    (define (dart-predictions objective-fn #:metric-fn [metric-fn #f] . callbacks)
      (predict (fit #:rounds 10 #:params dart #:objective-fn objective-fn
                    #:metric-fn metric-fn #:callbacks callbacks)
               deval))
    (define built-in (dart-predictions #f))
    (check-equal? (dart-predictions squared-error) built-in)
    (check-equal? (dart-predictions squared-error predicting #:metric-fn highest) built-in)
    (check-equal? (dart-predictions #f predicting #:metric-fn highest) built-in))

  (test-case "with several classes, an objective function trains the built-in one's dart model"
    (define fixture (read-fixture "multiclass-softprob"))
    (define classes-evals (fixture->evals fixture))
    (define (absolute-softmax-loss margins dm)
      (define-values (gradient _hessian) (softmax-loss margins dm))
      (values gradient (map abs gradient)))
    (define (dart-predictions objective-fn)
      (~> classes-evals
          (dict-ref "train")
          (train #:params (append (fixture-params fixture)
                                  '((booster . "dart") (rate_drop . 0.4) (one_drop . 1)
                                                       (base_score . 0.5)))
                 #:rounds 8
                 #:objective-fn objective-fn)
          (predict (dict-ref classes-evals "eval"))
          flatten))
    (check-false (python-difference "dart" (dart-predictions #f) (dart-predictions absolute-softmax-loss)
                                    #:tolerance 1e-5)))

  (define (check-metric-input fixture-name objective-fn output #:params [more-params '()])
    (define fixture (read-fixture fixture-name))
    (define evals (fixture->evals fixture))
    (define seen (make-hasheq))
    (define (metric predictions dm)
      (hash-set! seen dm predictions)
      (cons "none" 0))
    (define (check-seen model _round _scores)
      (for ([dm (in-list (map cdr evals))])
        (check-equal? (f32vector->list (hash-ref seen dm))
                      (flatten (predict model dm #:output output)))))
    (train (dict-ref evals "train")
           #:params (append (fixture-params fixture) more-params)
           #:rounds 4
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

  (test-case "a metric function sees every tree of a dart model, dropped or not"
    (define dart '((booster . "dart") (rate_drop . 0.5) (one_drop . 1)))
    (check-equal? (check-metric-input "regression" #f 'value #:params dart) '(1 1))
    (check-equal? (check-metric-input "binary" logistic-loss 'margin #:params dart) '(1 1)))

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
      (define (stop-with callbacks option)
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
                 #:early-stopping-rounds option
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
                  (apply max (scores-of accurate "eval" "accuracy")))))
