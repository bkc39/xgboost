#lang racket/base

;; The hyperparameters of the estimators.

(require (only-in racket/contract/base >=/c between/c flat-named-contract integer-in or/c)
         (only-in racket/format ~a ~s)
         (only-in racket/string string-prefix?)
         (only-in "input-contracts.rkt" explained)
         (only-in "input.rkt" column-name->string column-name?)
         (only-in "parameter-table.rkt" define-estimator-parameters define-parameters))

(provide classifier-parameters
         ranking-objective?
         regressor-parameters)

(define (ranking-objective? objective)
  (string-prefix? (column-name->string objective) "rank:"))

(define regression-objective/c
  (explained '(and/c (or/c string? symbol?) (not/c ranking-objective?))
             (lambda (objective)
               (cond
                 [(not (column-name? objective)) "expected a string or a symbol"]
                 [(ranking-objective? objective)
                  (~a (~s objective) " is a ranking objective, which a regressor cannot train")]
                 [else #f]))))

(define (named/c name pattern)
  (flat-named-contract name
                       (lambda (v)
                         (and (column-name? v) (regexp-match? pattern (column-name->string v))))))

(define tree-method/c
  (named/c '(or/c "auto" "hist" "approx" "exact") #px"^(?:auto|hist|approx|exact)$"))

(define device/c
  (named/c '(or/c "cpu" "cuda" "cuda:N" "gpu" "gpu:N") #px"^(?:cpu|(?:cuda|gpu)(?::[0-9]+)?)$"))

(define fraction/c (between/c 0 1))
(define nonnegative/c (>=/c 0))

(define-parameters
  [n-estimators 100 exact-positive-integer? #f ()]
  [objective "reg:squarederror" regression-objective/c objective ()]
  [learning-rate #f nonnegative/c learning_rate (eta)]
  [max-depth #f exact-nonnegative-integer? max_depth ()]
  [min-child-weight #f nonnegative/c min_child_weight ()]
  [gamma #f nonnegative/c gamma (min-split-loss)]
  [subsample #f fraction/c subsample ()]
  [colsample-bytree #f fraction/c colsample_bytree ()]
  [colsample-bynode #f fraction/c colsample_bynode ()]
  [reg-alpha #f nonnegative/c reg_alpha (alpha)]
  [reg-lambda #f nonnegative/c reg_lambda (lambda)]
  [scale-pos-weight #f nonnegative/c scale_pos_weight ()]
  [tree-method #f tree-method/c tree_method ()]
  [device #f device/c device ()]
  [n-jobs #f (or/c -1 exact-nonnegative-integer?) nthread (nthread)]
  [random-state 0 (integer-in 0 2147483647) seed (seed)])

(define eval-metric-elsewhere "eval_metric is not a hyperparameter here; use #:eval-metric")
(define early-stopping-elsewhere
  "early_stopping_rounds is not a hyperparameter here; use #:early-stopping-rounds")

(define-estimator-parameters regressor-parameters
  (n-estimators objective learning-rate max-depth min-child-weight gamma subsample
                colsample-bytree colsample-bynode reg-alpha reg-lambda tree-method device n-jobs
                random-state)
  #:refused ([eval-metric eval-metric-elsewhere]
             [early-stopping-rounds early-stopping-elsewhere]
             [num-class "num_class is for a classifier; use train for this objective"]))

(define-estimator-parameters classifier-parameters
  (n-estimators learning-rate max-depth min-child-weight gamma subsample colsample-bytree
                colsample-bynode reg-alpha reg-lambda scale-pos-weight tree-method device n-jobs
                random-state)
  #:refused ([eval-metric eval-metric-elsewhere]
             [early-stopping-rounds early-stopping-elsewhere]
             [num-class "num_class follows from the classes; use train for another"]
             [objective "objective follows from the classes; use train for another"]))
