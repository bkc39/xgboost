#lang racket/base

;; The random forests: they give the results of Python's XGBRFRegressor and
;; XGBRFClassifier, and train in one round.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict in-dict)
           (only-in racket/function negate)
           (only-in racket/list count)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           "estimator-data.rkt"
           "estimator-fixtures.rkt"
           "refusal.rkt")

  (check-estimator-fixtures "XGBRFRegressor" "XGBRFClassifier")
  (check-defaults 'forest-regressor "XGBRFRegressor")
  (check-defaults 'forest-binary "XGBRFClassifier")
  (check-defaults 'forest-multiclass "XGBRFClassifier")

  (define two-labels (relabel '("no" "yes" "no")))
  (define regressor (xgb-rf-regressor-fit X numbers #:params quiet))
  (define classifier (xgb-rf-classifier-fit X labels #:params quiet))

  (test-case "a forest is n-estimators trees in one round, for each of several classes"
    (define (check-trees fitted trees)
      (define b (booster-of fitted))
      (check-equal? (booster-boosted-rounds b) 1)
      (check-equal? (length (booster-dump b)) trees))
    (check-trees regressor 6)
    (check-trees (xgb-rf-regressor-fit X numbers) 100)
    (check-trees (xgb-rf-regressor-fit X numbers #:n-estimators 7) 7)
    (check-trees (xgb-rf-classifier-fit X two-labels #:n-estimators 7) 7)
    (check-trees (xgb-rf-classifier-fit X labels #:n-estimators 7) 21))

  (test-case "a forest is `train` with that many trees in parallel"
    (define weights (for/list ([i (in-range 90)]) (add1 (modulo i 3))))
    (define fitted
      (xgb-rf-regressor-fit X numbers #:n-estimators 7 #:max-depth 3 #:sample-weight weights))
    (define trained
      (train X #:labels numbers #:weights weights #:rounds 1
             #:params '((objective . "reg:squarederror") (num_parallel_tree . 7) (max_depth . 3)
                                                         (learning_rate . 1) (subsample . 0.8)
                                                         (colsample_bynode . 0.8)
                                                         (reg_lambda . 1e-5) (seed . 0))))
    (check-equal? (xgb-regressor-predict fitted X-test) (predict trained X-test)))

  (test-case "the hyperparameters of a forest, by any of their names"
    (define fitted
      (xgb-rf-regressor-fit X numbers #:n-estimators 3
                            #:params '((eta . 0.5) (lambda . 2) (subsample . 0.6)
                                                   (colsample_bynode . 0.9))))
    (for ([(key value) (in-dict '((learning_rate . 0.5) (reg_lambda . 2) (subsample . 0.6)
                                                        (colsample_bynode . 0.9)
                                                        (num_parallel_tree . 3)))])
      (check-configured fitted key value))
    (for ([(key value) (in-dict '((learning_rate . 1) (reg_lambda . 1e-5) (subsample . 0.8)
                                                      (colsample_bynode . 0.8)
                                                      (num_parallel_tree . 6)))])
      (check-configured regressor key value)
      (check-configured classifier key value))
    (check-not-equal? (xgb-regressor-predict fitted X-test) (xgb-regressor-predict regressor X-test)))

  (test-case "without a default of the forest it is XGBoost's"
    (define unset (xgb-rf-regressor-fit X numbers #:reg-lambda #f #:learning-rate #f))
    (check-configured unset 'reg_lambda 1)
    (check-configured unset 'learning_rate 0.3))

  (test-case "the hash of the hyperparameters makes the same forest"
    (for ([params-of (in-list (list xgb-rf-regressor-params xgb-rf-classifier-params))])
      (define params (params-of #:max-depth 2 #:n-estimators 6 #:params '((verbosity . 0))))
      (check-true (hash-eq? params))
      (check-equal? (params-of #:params params) params))
    (define by-hash
      (xgb-rf-regressor-fit X numbers #:params (xgb-rf-regressor-params #:params quiet)))
    (check-equal? (xgb-regressor-predict by-hash X-test) (xgb-regressor-predict regressor X-test)))

  (test-case "a forest goes by its random state"
    (define (predictions seed)
      (xgb-regressor-predict (xgb-rf-regressor-fit X numbers #:random-state seed #:params quiet)
                             X-test))
    (define (probabilities seed)
      (xgb-classifier-predict-proba
       (xgb-rf-classifier-fit X labels #:random-state seed #:params quiet)
       X-test))
    (for ([outcome (in-list (list predictions probabilities))])
      (check-equal? (outcome 7) (outcome 7))
      (check-not-equal? (outcome 7) (outcome 8))))

  (test-case "a forest has one round of scores"
    (define scored
      (xgb-rf-classifier-fit X labels #:params quiet #:eval-metric "merror"
                             #:eval-set (list (cons X labels))
                             #:verbose-eval #f))
    (match-define `(("validation_0" ("merror" ,error)))
      (booster-eval-history (booster-of scored)))
    (define wrong
      (count (negate equal?) (xgb-classifier-predict scored X) labels))
    (check-= error (/ wrong 90) 1e-6))

  (test-case "a loaded forest is a regressor or a classifier"
    (for ([copy (in-list (copies (booster-of regressor)))])
      (check-equal? (xgb-regressor-predict (booster->xgb-regressor-result copy) X-test)
                    (xgb-regressor-predict regressor X-test)))
    (for ([copy (in-list (copies (booster-of classifier)))])
      (define loaded (booster->xgb-classifier-result copy))
      (check-equal? (xgb-classifier-result-classes loaded) classes)
      (check-equal? (xgb-classifier-predict-proba loaded X-test)
                    (xgb-classifier-predict-proba classifier X-test))))

  (test-case "a forest cannot stop early"
    (define sentence "a random forest is trained in one round, so it cannot stop early")
    (refused contract xgb-rf-regressor-fit ("the #:early-stopping-rounds argument of" sentence)
             (xgb-rf-regressor-fit X numbers #:early-stopping-rounds 2
                                   #:eval-set (list (cons X numbers))))
    (refused contract xgb-rf-classifier-fit ("the #:early-stopping-rounds argument of" sentence)
             (xgb-rf-classifier-fit X labels #:early-stopping-rounds 2))
    (define params '((early_stopping_rounds . 2)))
    (refused contract xgb-rf-regressor-fit ("the #:params argument of" sentence)
             (xgb-rf-regressor-fit X numbers #:params params))
    (refused contract xgb-rf-classifier-params ("the #:params argument of" sentence)
             (xgb-rf-classifier-params #:params params))
    (check-pred xgb-regressor-result?
                (xgb-rf-regressor-fit X numbers #:early-stopping-rounds #f #:params quiet)))

  (test-case "a forest has no number of rounds"
    (define sentence "a random forest is trained in one round")
    (for ([key (in-list '(num_boost_round num-boost-round "num_boost_round"))])
      (define params (list (cons key 3)))
      (define (check-sentence who fit-rows targets)
        (define e
          (with-handlers ([exn:fail:contract? values])
            (fit-rows X targets #:params params)))
        (check-regexp-match (string-append "^" (symbol->string who) ": .*" sentence) (exn-message e))
        (check-false (regexp-match? "n-estimators" (exn-message e))))
      (check-sentence 'xgb-rf-regressor-fit xgb-rf-regressor-fit numbers)
      (check-sentence 'xgb-rf-classifier-fit xgb-rf-classifier-fit labels)))

  (test-case "the trees of a forest are its n-estimators"
    (for ([key (in-list '(num_parallel_tree num-parallel-tree "num_parallel_tree"))])
      (define sentence (format "~a is not a hyperparameter here; use #:n-estimators" key))
      (define params (list (cons key 3)))
      (refused contract xgb-rf-regressor-fit ("the #:params argument of" sentence)
               (xgb-rf-regressor-fit X numbers #:params params))
      (refused contract xgb-rf-classifier-fit ("the #:params argument of" sentence)
               (xgb-rf-classifier-fit X labels #:params params))
      (refused contract xgb-rf-regressor-params ("the #:params argument of" sentence)
               (xgb-rf-regressor-params #:params params))))

  (test-case "a forest refuses what the regressor and the classifier refuse"
    (refused contract xgb-rf-regressor-fit ("the #:objective argument of" "ranking objective")
             (xgb-rf-regressor-fit X numbers #:objective "rank:ndcg"))
    (refused contract xgb-rf-classifier-fit
             ("the #:params argument of" "objective follows from the classes")
             (xgb-rf-classifier-fit X labels #:params '((objective . "multi:softmax"))))
    (refused contract xgb-rf-classifier-fit
             ("the y argument of" "a classifier needs at least two classes")
             (xgb-rf-classifier-fit X (relabel '("a" "a" "a"))))
    (refused contract xgb-rf-regressor-fit ("the #:subsample argument of")
             (xgb-rf-regressor-fit X numbers #:subsample 1.1))
    (check-exn #rx"^xgb-rf-regressor-fit: .*reg:nothing"
               (lambda () (xgb-rf-regressor-fit X numbers #:objective "reg:nothing"))))

  (test-case "`train` does not take the hyperparameters of a forest"
    (define all-set
      (xgb-rf-regressor-params #:n-estimators 6 #:max-depth 2 #:min-child-weight 1 #:gamma 0
                               #:colsample-bytree 1 #:reg-alpha 0 #:tree-method "hist"
                               #:multi-strategy "one_output_per_tree" #:device "cpu" #:n-jobs 1))
    (check-false (memv #f (hash-values all-set)))
    (for ([params (in-list (list (xgb-rf-regressor-params) (xgb-rf-classifier-params) all-set))])
      (refused contract train ("the #:params argument of" "this is for a fit")
               (train X #:labels numbers #:params params)))))
