#lang racket/base

;; The checks of an estimator against the results of the Python class of the same kind.

;; test-runtime first: it pins OpenMP before the FFI loads.
(require "../private/test-runtime.rkt" ;; noqa
         (only-in racket/dict dict-keys dict-ref in-dict in-dict-values keyword-apply/dict)
         (only-in racket/list flatten range remove-duplicates)
         (only-in racket/match match match-define struct*)
         (only-in racket/string string-replace)
         rackunit
         (only-in threading ~>)
         (only-in "../core/estimator.rkt" sent-params)
         (only-in "../core/hyperparameters.rkt"
                  classifier-parameters
                  forest-classifier-parameters
                  forest-regressor-parameters
                  ranker-parameters
                  regressor-parameters)
         (only-in "../core/parameter-table.rkt" hyperparameters->params)
         "../main.rkt"
         "python-fixture.rkt")

(provide check-defaults
         check-estimator-fixtures
         check-python
         fixture-parameter)

(struct counterpart (fit params table predict importances booster))

(define (for-regressor fit params table)
  (counterpart fit
               params
               table
               xgb-regressor-predict
               xgb-regressor-result-feature-importances
               xgb-regressor-result-booster))

(define (for-classifier fit params table)
  (counterpart fit
               params
               table
               xgb-classifier-predict
               xgb-classifier-result-feature-importances
               xgb-classifier-result-booster))

(define (counterpart-of estimator)
  (match estimator
    ["XGBRegressor" (for-regressor xgb-regressor-fit xgb-regressor-params regressor-parameters)]
    ["XGBClassifier" (for-classifier xgb-classifier-fit xgb-classifier-params classifier-parameters)]
    ["XGBRFRegressor"
     (for-regressor xgb-rf-regressor-fit xgb-rf-regressor-params forest-regressor-parameters)]
    ["XGBRFClassifier"
     (for-classifier xgb-rf-classifier-fit xgb-rf-classifier-params forest-classifier-parameters)]
    ["XGBRanker"
     (counterpart xgb-ranker-fit
                  xgb-ranker-params
                  ranker-parameters
                  xgb-ranker-predict
                  xgb-ranker-result-feature-importances
                  xgb-ranker-result-booster)]))

(define (estimator-name fixture)
  (fixture-value fixture 'estimator))

(define (classifier? estimator)
  (and (member estimator '("XGBClassifier" "XGBRFClassifier")) #t))

(define (classes-in estimator labels)
  (and (classifier? estimator)
       (~> labels flatten remove-duplicates (sort <))))

;; Python's parameters: those that are keywords of a fit here, and the others.
(define keyword-names '("missing" "early_stopping_rounds" "eval_metric"))

(define (fixture-parameter fixture name default)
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
  ((counterpart-params (counterpart-of (estimator-name fixture))) #:params others))

(define (fit fixture)
  (define evals (fixture-ref fixture 'evals))
  (define (for-each-set key)
    (for/list ([fields (in-dict-values evals)])
      (dict-ref fields key #f)))
  (define training (fixture-ref fixture 'train))
  (define queries
    (cond
      [(dict-ref training 'group #f)
       => (lambda (group)
            (list (cons '#:eval-group (for-each-set 'group)) (cons '#:group group)))]
      [(dict-ref training 'qid #f)
       => (lambda (qid)
            (list (cons '#:eval-qid (for-each-set 'qid)) (cons '#:qid qid)))]
      [else '()]))
  (keyword-apply/dict (counterpart-fit (counterpart-of (estimator-name fixture)))
                      queries
                      (list (fixture-ref fixture 'train 'rows) (fixture-ref fixture 'train 'labels))
                      #:sample-weight (fixture-weights fixture 'train)
                      #:params (hyperparameters fixture)
                      #:missing (fixture-parameter fixture "missing" +nan.0)
                      #:early-stopping-rounds
                      (fixture-parameter fixture "early_stopping_rounds" #f)
                      #:eval-metric (metrics fixture)
                      #:eval-set (map cons (for-each-set 'rows) (for-each-set 'labels))
                      #:sample-weight-eval-set (for-each-set 'weights)
                      #:verbose-eval #f))

(define (fixture-rows fixture set)
  (match set
    ['train (fixture-ref fixture 'train 'rows)]
    [_ (fixture-ref fixture 'evals set 'rows)]))

(define (check-python what expected actual #:position [position "row"])
  (check-false (python-difference what expected (flatten actual) #:position position)))

(define (check-sets name fixture field predict-rows)
  (for ([(set expected) (in-dict (fixture-ref fixture field))])
    (check-python (format "~a ~a ~a" name field set)
                  expected
                  (predict-rows (fixture-rows fixture set)))))

(define (check-results name fixture result)
  (match-define (struct* counterpart
                         ([predict predict-rows] [importances importances] [booster booster-of]))
    (counterpart-of (estimator-name fixture)))
  (define booster (booster-of result))
  (define best (dict-ref fixture 'best-iteration #f))
  (check-sets name fixture 'predictions (lambda (rows) (predict-rows result rows)))
  (when (assq 'probabilities fixture)
    (check-sets name fixture 'probabilities
                (lambda (rows) (xgb-classifier-predict-proba result rows))))
  (check-python (string-append name " importances")
                (fixture-ref fixture 'importances)
                (importances result)
                #:position "feature")
  (check-equal? (booster-best-iteration booster) (and best (car best)))
  (unless best
    (check-equal? (booster-boosted-rounds booster) (fixture-value fixture 'rounds))))

(define (check-history name fixture result)
  (define booster-of (counterpart-booster (counterpart-of (estimator-name fixture))))
  (define history
    (for*/list ([(set metrics) (in-dict (booster-eval-history (booster-of result)))]
                [(metric scores) (in-dict metrics)])
      (cons (list set metric) scores)))
  (define expected
    (for/list ([row (in-list (fixture-ref fixture 'history))])
      (match-define (list* set metric scores) row)
      (cons (list set metric) scores)))
  (check-equal? (dict-keys history) (dict-keys expected))
  (for ([(key scores) (in-dict expected)])
    (check-python (format "~a ~a" name key) scores (dict-ref history key) #:position "round")))

;; Racket has XGBoost's own names, always sends the seed, and asks for the check of names
;; that Python's `Booster` asks for itself. Its `train` sends the metrics.
(define (python-name key)
  (match (format "~a" key)
    ["nthread" "n_jobs"]
    ["seed" "random_state"]
    [name (string-replace name "-" "_")]))

(define (check-sent expected estimator own labels)
  (define table (counterpart-table (counterpart-of estimator)))
  (define sent
    (for/hash ([(key value) (in-dict (sent-params (hyperparameters->params table own)
                                                  (classes-in estimator labels)))])
      (values (python-name key) value)))
  (define python
    (for/fold ([params (hash "random_state" 0 "validate_parameters" #t)])
              ([(key value) (in-dict (fixture-params expected 'sent))]
               #:unless (equal? key "eval_metric"))
      (hash-set params key value)))
  (check-equal? sent python))

;; Fits as each fixture of a Python class of `estimators` says, and compares the results.
(define (check-estimator-fixtures . estimators)
  (define chosen
    (for*/list ([name (in-list estimator-fixture-names)]
                [fixture (in-value (read-estimator-fixture name))]
                #:when (member (estimator-name fixture) estimators))
      (cons name fixture)))
  (test-case "there is a fixture for each estimator"
    (for ([estimator (in-list estimators)])
      (check-not-false (member estimator (map estimator-name (map cdr chosen))))))
  (for ([(name fixture) (in-dict chosen)])
    (define result (fit fixture))
    (test-case (string-append name ": predictions, importances and rounds")
      (check-results name fixture result))
    (test-case (string-append name ": the history of the scores")
      (check-history name fixture result))
    (test-case (string-append name ": what is sent to XGBoost")
      (check-sent fixture
                  (estimator-name fixture)
                  (hyperparameters fixture)
                  (fixture-ref fixture 'train 'labels)))))

;; Without hyperparameters `estimator` sends what Python sends, and trains as many rounds.
;; name: that of its entry in estimator-defaults.rktd.
(define (check-defaults name estimator #:queries [queries '()])
  (match-define (struct* counterpart ([fit fit-rows] [params params] [booster booster-of]))
    (counterpart-of estimator))
  (define expected (fixture-ref (read-fixture "other/estimator-defaults") name))
  (define labels (fixture-ref expected 'labels))
  (test-case (format "~a: the defaults are Python's" name)
    (check-sent expected estimator (params) labels)
    (define rows (map list (range (length labels))))
    (define result (keyword-apply/dict fit-rows queries (list rows labels)))
    (check-equal? (booster-boosted-rounds (booster-of result)) (fixture-value expected 'rounds))))
