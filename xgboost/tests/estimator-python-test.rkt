#lang racket/base

;; The estimators give the results of Python's XGBRegressor and XGBClassifier.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict dict-keys dict-ref dict-remove in-dict)
           (only-in racket/list flatten range remove-duplicates)
           (only-in racket/match match match-define match-lambda)
           (only-in racket/string string-replace)
           rackunit
           (only-in threading ~>)
           (only-in "../core/estimator.rkt" sent-params)
           (only-in "../core/hyperparameters.rkt" classifier-parameters regressor-parameters)
           (only-in "../core/parameter-table.rkt" hyperparameters->params)
           "../main.rkt"
           (only-in "estimator-data.rkt" booster-of)
           "python-fixture.rkt"
           "refusal.rkt")

  (define (classifier? fixture)
    (equal? (fixture-value fixture 'estimator) "XGBClassifier"))

  (define (labels-in labels)
    (~> labels remove-duplicates (sort <)))

  ;; Python's parameters: those that are keywords of a fit here, and the others.
  (define keyword-names '("missing" "early_stopping_rounds" "eval_metric"))

  (define (parameter fixture name default)
    (dict-ref (fixture-params fixture) name default))

  (define (metrics fixture)
    (define names
      (for/list ([(name value) (in-dict (fixture-params fixture))]
                 #:when (equal? name "eval_metric"))
        value))
    (and (pair? names) names))

  (define (hyperparameters fixture)
    (define others
      (for/list ([(name value) (in-dict (fixture-params fixture))]
                 #:unless (member name keyword-names))
        (cons name value)))
    (if (classifier? fixture)
        (xgb-classifier-params #:params others)
        (xgb-regressor-params #:params others)))

  (define (fit fixture)
    (define evals (dict-keys (fixture-ref fixture 'evals)))
    (define fit-estimator (if (classifier? fixture) xgb-classifier-fit xgb-regressor-fit))
    (fit-estimator (fixture-ref fixture 'train 'rows)
                   (fixture-ref fixture 'train 'labels)
                   #:sample-weight (fixture-weights fixture 'train)
                   #:params (hyperparameters fixture)
                   #:missing (parameter fixture "missing" +nan.0)
                   #:early-stopping-rounds (parameter fixture "early_stopping_rounds" #f)
                   #:eval-metric (metrics fixture)
                   #:eval-set (for/list ([set (in-list evals)])
                                (cons (fixture-ref fixture 'evals set 'rows)
                                      (fixture-ref fixture 'evals set 'labels)))
                   #:sample-weight-eval-set (for/list ([set (in-list evals)])
                                              (eval-weights fixture set))
                   #:verbose-eval #f))

  (define (eval-weights fixture set)
    (match (assq 'weights (fixture-ref fixture 'evals set))
      [(cons _ weights) weights]
      [#f #f]))

  (define (fixture-rows fixture set)
    (match set
      ['train (fixture-ref fixture 'train 'rows)]
      [_ (fixture-ref fixture 'evals set 'rows)]))

  (define (history->rows history)
    (for*/list ([(set metrics) (in-dict history)]
                [(metric scores) (in-dict metrics)])
      (cons (list set metric) scores)))

  (define fits
    (for/list ([name (in-list estimator-fixture-names)])
      (define fixture (read-estimator-fixture name))
      (list name fixture (fit fixture))))

  (define (check-python what expected actual #:position [position "row"])
    (check-false (python-difference what expected (flatten actual) #:position position)))

  (define (check-sets name fixture field predict-rows)
    (for ([(set expected) (in-dict (fixture-ref fixture field))])
      (check-python (format "~a ~a ~a" name field set)
                    expected
                    (predict-rows (fixture-rows fixture set)))))

  (define (check-model fixture name result booster)
    (define-values (predictor importances)
      (if (classifier? fixture)
          (values xgb-classifier-predict xgb-classifier-result-feature-importances)
          (values xgb-regressor-predict xgb-regressor-result-feature-importances)))
    (check-sets name fixture 'predictions (lambda (rows) (predictor result rows)))
    (when (classifier? fixture)
      (check-sets name fixture 'probabilities
                  (lambda (rows) (xgb-classifier-predict-proba result rows))))
    (check-python (string-append name " importances")
                  (fixture-ref fixture 'importances)
                  (importances result)
                  #:position "feature")
    (check-equal? (booster-best-iteration booster)
                  (match (assq 'best-iteration fixture)
                    [(list _ best) best]
                    [#f #f])))

  ;; Racket has XGBoost's own names, always sends the seed, and asks for the check of names
  ;; that Python's `Booster` asks for itself. Its `train` sends the metrics.
  (define (python-name key)
    (match (format "~a" key)
      ["nthread" "n_jobs"]
      ["seed" "random_state"]
      [name (string-replace name "-" "_")]))

  (define (check-sent expected own classes)
    (define table (if classes classifier-parameters regressor-parameters))
    (define sent
      (for/hash ([(key value)
                  (in-dict (sent-params (hyperparameters->params table own) classes))])
        (values (python-name key) value)))
    (define python
      (for/fold ([params (hash "random_state" 0 "validate_parameters" #t)])
                ([(key value) (in-dict (fixture-params expected 'sent))]
                 #:unless (equal? key "eval_metric"))
        (hash-set params key value)))
    (check-equal? sent python)
    (check-equal? (hash-ref own 'n-estimators) (fixture-value expected 'rounds)))

  (test-case "there is a fixture for each estimator"
    (define kinds (map (match-lambda [(list _ fixture _) (classifier? fixture)]) fits))
    (check-equal? (length (remove-duplicates kinds)) 2))

  (for ([each (in-list fits)])
    (match-define (list name fixture result) each)
    (define booster (booster-of result))

    (test-case (string-append name ": predictions, importances and the best round")
      (check-model fixture name result booster))

    (test-case (string-append name ": the history of the scores")
      (define history (history->rows (booster-eval-history booster)))
      (define expected
        (for/list ([row (in-list (fixture-ref fixture 'history))])
          (match-define (list* set metric scores) row)
          (cons (list set metric) scores)))
      (check-equal? (dict-keys history) (dict-keys expected))
      (for ([(key scores) (in-dict expected)])
        (check-python (format "~a ~a" name key) scores (dict-ref history key) #:position "round")))

    (test-case (string-append name ": what is sent to XGBoost")
      (define classes
        (and (classifier? fixture) (labels-in (fixture-ref fixture 'train 'labels))))
      (check-sent fixture (hyperparameters fixture) classes)))

  (test-case "without arguments the parameters are Python's defaults"
    (define defaults (read-fixture "other/estimator-defaults"))
    (for ([estimator (in-list '(regressor classifier-binary classifier-multiclass))])
      (define expected (fixture-ref defaults estimator))
      (define regressor? (eq? estimator 'regressor))
      (check-sent expected
                  (if regressor? (xgb-regressor-params) (xgb-classifier-params))
                  (and (not regressor?) (labels-in (fixture-ref expected 'labels))))))

  (test-case "a fit without hyperparameters trains Python's number of rounds"
    (define X (map list (range 6)))
    (for ([result (in-list (list (xgb-regressor-fit X (range 6))
                                 (xgb-classifier-fit X '(0 1 0 1 0 1))))])
      (check-equal? (booster-boosted-rounds (booster-of result)) 100)))

  (define (load-fixture-model fixture)
    (~> fixture (fixture-value 'model) string->bytes/utf-8 model-bytes->booster))

  (test-case "a model of several labels for each row is not a classifier here"
    (define fixture (read-fixture "other/multi-label"))
    (define b (load-fixture-model fixture))
    (check-python "probabilities"
                  (fixture-ref fixture 'probabilities)
                  (predict b (fixture-ref fixture 'rows)))
    (refused read booster->xgb-classifier-result
             ("the model does not choose one of several classes for each row"
              "objective: \"binary:logistic\"" "outputs: 2")
             (booster->xgb-classifier-result b)))

  (test-case "a model that Python saved"
    (define fixture (read-estimator-fixture "classifier-binary"))
    (define loaded (booster->xgb-classifier-result (load-fixture-model fixture)))
    (check-equal? (xgb-classifier-result-classes loaded) '(0 1))
    ;; It does not say what was missing.
    (define marker (parameter fixture "missing" #f))
    (define (unmark row)
      (map (lambda (x) (if (= x marker) +nan.0 x)) row))
    (define rows (map unmark (fixture-ref fixture 'evals 'validation_0 'rows)))
    (check-python "predictions"
                  (fixture-ref fixture 'predictions 'validation_0)
                  (xgb-classifier-predict loaded rows))
    (check-python "probabilities"
                  (fixture-ref fixture 'probabilities 'validation_0)
                  (xgb-classifier-predict-proba loaded rows))))
