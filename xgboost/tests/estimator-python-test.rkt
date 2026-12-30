#lang racket/base

;; The estimators give the results of Python's XGBRegressor and XGBClassifier.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "estimator-fixtures.rkt"
           "python-fixture.rkt")

  ;; XGBoost warns that the boosters gblinear and dart are deprecated.
  (xgboost-set-global-config! "{\"verbosity\": 0}")

  (check-estimator-fixtures "XGBRegressor" "XGBClassifier")
  (check-defaults 'regressor "XGBRegressor")
  (check-defaults 'classifier-binary "XGBClassifier")
  (check-defaults 'classifier-multiclass "XGBClassifier")
  (check-defaults 'classifier-two-labels "XGBClassifier")
  (check-defaults 'regressor-two-targets "XGBRegressor")

  (define (load-fixture-model fixture)
    (~> fixture (fixture-value 'model) string->bytes/utf-8 model-bytes->booster))

  (test-case "a model of several labels for each row that Python saved"
    (define fixture (read-fixture "other/multi-label"))
    (define loaded (booster->xgb-classifier-result (load-fixture-model fixture)))
    (define rows (fixture-ref fixture 'rows))
    (check-equal? (xgb-classifier-result-classes loaded) '(0 1))
    (check-python "probabilities"
                  (fixture-ref fixture 'probabilities)
                  (xgb-classifier-predict-proba loaded rows))
    (check-python "labels"
                  (fixture-ref fixture 'predictions)
                  (xgb-classifier-predict loaded rows)))

  (test-case "a model that Python saved"
    (define fixture (read-estimator-fixture "classifier-binary"))
    (define loaded (booster->xgb-classifier-result (load-fixture-model fixture)))
    (check-equal? (xgb-classifier-result-classes loaded) '(0 1))
    ;; It does not say what was missing.
    (define marker (fixture-parameter fixture "missing" #f))
    (define (unmark row)
      (map (lambda (x) (if (= x marker) +nan.0 x)) row))
    (define rows (map unmark (fixture-ref fixture 'evals 'validation_0 'rows)))
    (check-python "predictions"
                  (fixture-ref fixture 'predictions 'validation_0)
                  (xgb-classifier-predict loaded rows))
    (check-python "probabilities"
                  (fixture-ref fixture 'probabilities 'validation_0)
                  (xgb-classifier-predict-proba loaded rows)))

  (test-case "a model of several labels that Python fitted with the weight of the second class"
    (define fixture (read-estimator-fixture "classifier-two-labels"))
    (define loaded (booster->xgb-classifier-result (load-fixture-model fixture)))
    (define rows (fixture-ref fixture 'evals 'validation_0 'rows))
    (check-python "predictions"
                  (fixture-ref fixture 'predictions 'validation_0)
                  (xgb-classifier-predict loaded rows))
    (check-python "probabilities"
                  (fixture-ref fixture 'probabilities 'validation_0)
                  (xgb-classifier-predict-proba loaded rows))))
