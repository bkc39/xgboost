#lang racket/base

(module+ test
  (require datasets/core
           (only-in racket/list first flatten make-list)
           (only-in racket/match match-define)
           rackunit
           xgboost
           (only-in "python-fixture.rkt" python-difference))

  (define diabetes (load-dataset-table 'diabetes))
  (define cancer
    (load-dataset-table 'breast-cancer
                        #:columns '("diagnosis" "radius-mean" "texture-mean" "smoothness-mean")))
  (define titanic (load-dataset-table 'titanic))
  (define air (load-dataset-table 'airquality))
  (define weather '("solar-r" "wind"))
  (define days-of-month (list 31 30 31 31 30))

  (define (warmth . bounds)
    (for/list ([temp (in-vector (dataset-table-column air "temp"))])
      (for/sum ([bound (in-list bounds)] #:when (>= temp bound))
        1)))

  ;; `predict` reads its table anew each time: XGBoost keeps the predictions of a DMatrix it has seen.
  (define (check-devices-agree booster predict)
    (check-regexp-match #rx"\"device\":\"cuda" (booster-config booster))
    (define on-gpu (flatten (predict)))
    (booster-set-param! booster 'device "cpu")
    (check-regexp-match #rx"\"device\":\"cpu" (booster-config booster))
    (define on-cpu (flatten (predict)))
    (check-equal? (length on-gpu) (length on-cpu))
    (check > (apply max on-gpu) (apply min on-gpu))
    (for ([a (in-list on-gpu)] [b (in-list on-cpu)])
      (check-= a b (* 1e-4 (max 1 (abs b))))))

  (define (check-regressor fit)
    (check-devices-agree (xgb-regressor-result-booster fit)
                         (lambda () (xgb-regressor-predict fit diabetes))))

  (define (check-classifier fit table)
    (check-devices-agree (xgb-classifier-result-booster fit)
                         (lambda () (xgb-classifier-predict-proba fit table))))

  ;; The CPU makes the bins for both.
  (define (check-same-model fit-on)
    (define fits (map fit-on '("cpu" "cuda")))
    (for ([fit (in-list fits)] [device (in-list '("cpu" "cuda"))])
      (define b (xgb-regressor-result-booster fit))
      (check-regexp-match (string-append "\"device\":\"" device) (booster-config b))
      (check-pred quantile-dmatrix? (first (booster-cache b))))
    (match-define (list on-cpu on-gpu) (map (lambda (fit) (xgb-regressor-predict fit diabetes)) fits))
    (check-false (python-difference "CPU and GPU" on-cpu on-gpu)))

  (when (cuda-available?)
    (test-case "a GPU trains the model of the CPU"
      (check-same-model
       (lambda (device)
         (xgb-regressor-fit diabetes "response" #:n-estimators 30 #:device device)))
      (check-same-model
       (lambda (device)
         (xgb-regressor-fit diabetes
                            "response"
                            #:n-estimators 30
                            #:sample-weight (for/list ([i (in-range 442)]) (add1 (modulo i 3)))
                            #:params '((max_bin . 32))
                            #:device device))))

    (test-case "a regressor"
      (check-regressor (xgb-regressor-fit diabetes "response" #:n-estimators 30 #:device "cuda")))

    (test-case "a regressor that stops early"
      (define X (load-dataset-table 'diabetes #:columns '("bmi" "map" "ltg")))
      (define y (vector->list (dataset-table-column diabetes "response")))
      (define fit
        (xgb-regressor-fit X
                           y
                           #:n-estimators 200
                           #:learning-rate 0.5
                           #:eval-set (list (cons X (reverse y)))
                           #:early-stopping-rounds 5
                           #:verbose-eval #f
                           #:device "cuda"))
      (check < (booster-boosted-rounds (xgb-regressor-result-booster fit)) 200)
      (check-regressor fit))

    (test-case "a classifier of two classes"
      (check-classifier (xgb-classifier-fit cancer "diagnosis" #:n-estimators 30 #:device "cuda")
                        cancer))

    (test-case "a classifier of three classes"
      (define iris (load-dataset-table 'iris))
      (check-classifier (xgb-classifier-fit iris "species" #:n-estimators 30 #:device "cuda") iris))

    (test-case "categories and weights"
      (check-classifier (xgb-classifier-fit titanic
                                            "survived"
                                            #:categorical #t
                                            #:sample-weight "frequency"
                                            #:n-estimators 20
                                            #:device "cuda")
                        titanic))

    (for ([objective (in-list '("rank:ndcg" "rank:pairwise" "rank:map"))]
          [grades (in-list (list (warmth 80 90) (warmth 80 90) (warmth 80)))])
      (test-case objective
        (define X (load-dataset-table 'airquality #:columns weather))
        (define fit
          (xgb-ranker-fit X
                          grades
                          #:group days-of-month
                          #:sample-weight (make-list (length days-of-month) 2.0)
                          #:objective objective
                          #:n-estimators 30
                          #:device "cuda"))
        (check-devices-agree (xgb-ranker-result-booster fit) (lambda () (xgb-ranker-predict fit X)))))

    (test-case "random forests"
      (check-regressor (xgb-rf-regressor-fit diabetes "response" #:n-estimators 50 #:device "cuda"))
      (check-classifier (xgb-rf-classifier-fit cancer "diagnosis" #:n-estimators 50 #:device "cuda")
                        cancer))

    (test-case "cv"
      (define history
        (cv diabetes
            #:labels "response"
            #:rounds 10
            #:folds 3
            #:params '((device . "cuda"))
            #:verbose-eval #f))
      (check-true (and history #t)))))
