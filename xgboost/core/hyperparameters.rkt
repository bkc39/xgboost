#lang racket/base

(require (for-syntax racket/base)
         (only-in racket/contract/base >=/c and/c between/c flat-named-contract integer-in or/c)
         (only-in racket/format ~a ~s)
         (only-in racket/string string-prefix?)
         syntax/parse/define
         (only-in "input-contracts.rkt" explained)
         (only-in "input.rkt" column-name->string column-name?)
         (only-in "parameter-table.rkt"
                  define-derived-parameters
                  define-estimator-parameters
                  define-parameters))

(provide classifier-parameters
         forest-classifier-parameters
         forest-regressor-parameters
         no-early-stopping
         ranker-parameters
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

(define (choice/c . names)
  (apply or/c (append names (map string->symbol names))))

(define ranker-objectives '("rank:ndcg" "rank:map" "rank:pairwise"))

(define ranker-objective/c
  (explained `(or/c ,@ranker-objectives)
             (lambda (objective)
               (and (not (and (column-name? objective)
                              (member (column-name->string objective) ranker-objectives)))
                    (apply format "expected ~s, ~s or ~s" ranker-objectives)))))

(define tree-method/c (choice/c "auto" "hist" "approx" "exact"))

(define multi-strategy/c (choice/c "one_output_per_tree" "multi_output_tree"))

(define device/c
  (flat-named-contract
   '(or/c "cpu" "cuda" "cuda:N" "gpu" "gpu:N")
   (lambda (v)
     (and (column-name? v)
          (regexp-match? #px"^(?:cpu|(?:cuda|gpu)(?::[0-9]+)?)$" (column-name->string v))))))

(define fraction/c (between/c 0 1))
(define nonnegative/c (>=/c 0))
(define finite-nonnegative/c
  (flat-named-contract '(and/c (>=/c 0) rational?)
                       (and/c nonnegative/c (lambda (v) (rational? (real->double-flonum v))))))

(define-parameters
  [n-estimators 100 exact-positive-integer? #f ()]
  [objective "reg:squarederror" regression-objective/c objective ()]
  [learning-rate #f finite-nonnegative/c learning_rate (eta)]
  [max-depth #f exact-nonnegative-integer? max_depth ()]
  [min-child-weight #f nonnegative/c min_child_weight ()]
  [gamma #f nonnegative/c gamma (min-split-loss)]
  [subsample #f fraction/c subsample ()]
  [colsample-bytree #f fraction/c colsample_bytree ()]
  [colsample-bynode #f fraction/c colsample_bynode ()]
  [reg-alpha #f nonnegative/c reg_alpha (alpha)]
  [reg-lambda #f nonnegative/c reg_lambda (lambda)]
  [scale-pos-weight #f finite-nonnegative/c scale_pos_weight ()]
  [tree-method #f tree-method/c tree_method ()]
  [multi-strategy #f multi-strategy/c multi_strategy ()]
  [device #f device/c device ()]
  [n-jobs #f (or/c -1 exact-nonnegative-integer?) nthread (nthread)]
  [random-state 0 (integer-in 0 2147483647) seed (seed)])

;; XGBoost would only warn of these. They are the other arguments of a fit, and those that
;; Python's classes or its `train` have besides.
(define fit-arguments
  (hasheq 'ncol "#:ncol"
          'columns "#:columns"
          'missing "#:missing"
          'categorical "#:categorical"
          'enable-categorical "#:categorical"
          'unseen-category "#:unseen-category"
          'sample-weight "#:sample-weight"
          'eval-set "#:eval-set"
          'sample-weight-eval-set "#:sample-weight-eval-set"
          'eval-metric "#:eval-metric"
          'early-stopping-rounds "#:early-stopping-rounds"
          'verbose-eval "#:verbose-eval"
          'verbose "#:verbose-eval"
          'num-boost-round "#:n-estimators"
          'importance-type "booster-feature-score"
          'feature-types "#:categorical"
          'callbacks "train"
          'base-margin "dmatrix and train"
          'base-margin-eval-set "dmatrix and train"
          'feature-weights "dmatrix and train"
          'xgb-model "train with #:from"))

(define-estimator-parameters regressor-parameters
  (n-estimators objective learning-rate max-depth min-child-weight gamma subsample
                colsample-bytree colsample-bynode reg-alpha reg-lambda tree-method multi-strategy
                device n-jobs random-state)
  #:refused ([num-class "num_class is for a classifier; use train for this objective"])
  #:elsewhere fit-arguments)

(define-estimator-parameters classifier-parameters
  (n-estimators learning-rate max-depth min-child-weight gamma subsample colsample-bytree
                colsample-bynode reg-alpha reg-lambda scale-pos-weight tree-method multi-strategy
                device n-jobs random-state)
  #:refused ([num-class "num_class follows from the classes; use train for another"]
             [objective "objective follows from the classes; use train for another"])
  #:elsewhere fit-arguments)

(define-derived-parameters ranker-parameters regressor-parameters
  ([objective "rank:ndcg" #:contract ranker-objective/c])
  #:refused ([num-class "num_class is for a classifier"])
  #:elsewhere (hash-set* fit-arguments
                         'group "#:group"
                         'qid "#:qid"
                         'eval-group "#:eval-group"
                         'eval-qid "#:eval-qid"))

(define one-round "a random forest is trained in one round")
(define no-early-stopping (string-append one-round ", so it cannot stop early"))
(define forest-arguments (hash-set fit-arguments 'num-parallel-tree "#:n-estimators"))

(define-syntax-parse-rule (define-forest-parameters table:id base:id) ;; noqa
  (define-derived-parameters table base ;; noqa
    ([n-estimators 100 #:sent-as num_parallel_tree]
     [learning-rate 1.0]
     [subsample 0.8]
     [colsample-bynode 0.8]
     [reg-lambda 1e-5])
    #:refused ([early-stopping-rounds no-early-stopping] [num-boost-round one-round])
    #:elsewhere forest-arguments))

(define-forest-parameters forest-regressor-parameters regressor-parameters)
(define-forest-parameters forest-classifier-parameters classifier-parameters)
