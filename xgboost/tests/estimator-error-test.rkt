#lang racket/base

;; What the estimators refuse. Each error is of the function that was called, and names the
;; argument.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           (only-in ffi/vector f32vector make-f32vector)
           (only-in polars polars-null series)
           (only-in racket/dict dict-keys dict-set in-dict)
           (only-in racket/flonum flvector)
           (only-in racket/list take)
           (only-in racket/match match-define)
           (only-in racket/set list->seteq)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           "../main.rkt"
           "categorical-table.rkt"
           "estimator-data.rkt"
           "log-lines.rkt"
           "refusal.rkt")

  (define rows '((1.0 0.5) (2.0 1.5) (3.0 0.0) (4.0 2.0)))
  (define ys '(1.0 2.0 3.0 4.0))
  (define words '("a" "b" "a" "b"))
  (define table
    (dataset-table '("u" "v" "w") '((1.0 2.0 3.0 4.0) (0.5 1.5 0.0 2.0) ("a" "b" "a" "b"))))

  (define-syntax-parse-rule (check-both (pattern ...) argument ...)
    (begin
      (refused contract xgb-regressor-fit (pattern ...) (xgb-regressor-fit rows ys argument ...))
      (refused contract xgb-classifier-fit (pattern ...)
               (xgb-classifier-fit rows words argument ...))))

  (test-case "X is data, not a DMatrix"
    (define dm (dmatrix rows #:labels ys))
    (refused contract xgb-regressor-fit ("the X argument of") (xgb-regressor-fit dm ys))
    (refused contract xgb-classifier-fit ("the X argument of") (xgb-classifier-fit dm words))
    (refused contract xgb-regressor-fit ("X is an f32vector, which needs #:ncol")
             (xgb-regressor-fit (make-f32vector 4 1.0) ys)))

  (test-case "y has one number for each row"
    (refused contract xgb-regressor-fit ("the y argument of" "3" "4")
             (xgb-regressor-fit rows '(1 2 3)))
    (refused contract xgb-regressor-fit ("the y argument of") (xgb-regressor-fit rows #f))
    (refused contract xgb-regressor-fit ("the y argument of" "\"z\"") (xgb-regressor-fit table "z"))
    (refused contract xgb-regressor-fit ("the y argument of") (xgb-regressor-fit rows "u"))
    (refused read xgb-regressor-fit ("y has an element that is not a real number" "row: 0")
             (xgb-regressor-fit rows words))
    (refused read xgb-regressor-fit ("y " "row: 0") (xgb-regressor-fit table "w"))
    (refused read xgb-regressor-fit ("y " "row: 3") (xgb-regressor-fit rows '(1 2 3 +nan.0))))

  (test-case "y has one label for each row"
    (define-syntax-parse-rule (check-labels labels (pattern ...))
      (refused contract xgb-classifier-fit ("the y argument of" pattern ...)
               (xgb-classifier-fit rows labels)))
    (check-labels '("a" "b" "a") ("3" "4"))
    (check-labels #f ())
    (check-labels '("a" "b" "a" 1.5)
                  ("label 3 is 1.5; a label is an exact integer, a string or a symbol"))
    (check-labels '(#t #f #t #f) ("label 0 is #t; a label is"))
    (check-labels '(1.0 0.0 1.0 0.0) ("label 0 is 1.0; a label is"))
    (check-labels '("a" "b" "a" 1) ("label 0 is a string and label 3 is an integer"))
    (check-labels '(a b "a" b) ("label 0 is a symbol and label 2 is a string"))
    (check-labels (list "a" "b" "a" dataset-missing) ("label 3 is missing"))
    (check-labels (series (list "a" polars-null "a" "b")) ("label 1 is missing"))
    (check-labels '("a" "a" "a" "a")
                  ("every label is \"a\"; a classifier needs at least two classes"))
    (refused contract xgb-classifier-fit ("the y argument of" "\"z\"") (xgb-classifier-fit table "z"))
    (refused contract xgb-classifier-fit ("the y argument of" "label 0 is 1.0")
             (xgb-classifier-fit table "u")))

  (test-case "a weight for each row"
    (check-both ("the #:sample-weight argument of" "3" "4") #:sample-weight '(1 2 3))
    (refused read xgb-classifier-fit ("#:sample-weight has a negative element" "row: 3")
             (xgb-classifier-fit rows words #:sample-weight '(1 2 3 -1))))

  (test-case "evaluation sets are pairs of data and what y is"
    (define set-0 "evaluation set \"validation_0\": ")
    (check-both ("the #:eval-set argument of" "expected a list of pairs (cons X y)")
                #:eval-set (list rows 3))
    (check-both ("the #:eval-set argument of" "expected a list of pairs (cons X y)")
                #:eval-set (cons rows ys))
    (check-both ("the #:eval-set argument of" set-0)
                #:eval-set (list (cons (dmatrix rows #:labels ys) ys)))
    (check-both ("the #:eval-set argument of" set-0 "1" "2")
                #:eval-set (list (cons (take rows 2) '(1))))
    (check-both ("the #:eval-set argument of" set-0) #:eval-set (list (cons (make-f32vector 3) '(1))))
    (check-both ("the #:eval-set argument of" set-0 "only when X is one")
                #:eval-set (list (cons table ys)))
    (refused contract xgb-classifier-fit
             ("the #:eval-set argument of" "evaluation set \"validation_1\": label 1 is 2.5")
             (xgb-classifier-fit rows words
                                 #:eval-set (list (cons rows words) (cons rows '("a" 2.5 "a" "b"))))))

  (test-case "an evaluation set has the labels and features of the training data"
    (refused read xgb-classifier-fit
             ("#:eval-set has a label that the training data does not have"
              "evaluation set: \"validation_0\"" "row: 2" "label: \"c\"" "classes: '(\"a\" \"b\")")
             (xgb-classifier-fit rows words #:eval-set (list (cons rows '("a" "b" "c" "b")))))
    (refused read xgb-classifier-fit
             ("#:eval-set has a label that the training data does not have" "label: 0")
             (xgb-classifier-fit rows words #:eval-set (list (cons rows '(0 1 0 1)))))
    (refused read xgb-regressor-fit
             ("#:eval-set has no column that the model was trained with" "column: \"v\""
              "evaluation set: \"validation_0\"")
             (xgb-regressor-fit table "u" #:columns '("v") #:n-estimators 1
                                #:eval-set (list (cons (dataset-table '("u") '((1.0 2.0))) "u"))))
    (refused read xgb-regressor-fit ("#:eval-set does not have the model's feature names")
             (xgb-regressor-fit table "u" #:columns '("v")
                                #:eval-set (list (cons '((1.0) (2.0)) '(1 2)))))
    (refused read xgb-regressor-fit
             ("#:eval-set does not have the model's number of features" "features: 2" "columns: 1"
              "evaluation set: \"validation_0\"")
             (xgb-regressor-fit rows ys #:eval-set (list (cons '((1.0) (2.0)) '(1 2)))))
    (define pink (columns->table '(("color" "pink") ("size" 1.0))))
    (refused read xgb-regressor-fit ("#:eval-set" "evaluation set: \"validation_0\"" "pink")
             (xgb-regressor-fit (columns->table toy) toy-labels #:categorical #t
                                #:eval-set (list (cons pink '(1.0))))))

  (test-case "weights for each evaluation set"
    (define sets (list (cons rows ys) (cons rows ys)))
    (define-syntax-parse-rule (check-weights weights (pattern ...))
      (refused contract xgb-regressor-fit ("the #:sample-weight-eval-set argument of" pattern ...)
               (xgb-regressor-fit rows ys #:eval-set sets #:sample-weight-eval-set weights)))
    (check-weights (list ys) ("there are 2 evaluation sets, but 1 entry"))
    (check-weights (list ys ys ys) ("there are 2 evaluation sets, but 3 entries"))
    (check-weights (list #f '(1 2 3)) ("evaluation set \"validation_1\": " "3" "4"))
    (refused read xgb-regressor-fit
             ("#:sample-weight-eval-set has a negative element" "evaluation set: \"validation_1\"")
             (xgb-regressor-fit rows ys #:eval-set sets
                                #:sample-weight-eval-set (list ys '(1 2 3 -1))))
    (check-weights "w" ("expected a list of the weights of each evaluation set"))
    (refused contract xgb-regressor-fit ("there are 0 evaluation sets, but 1 entry")
             (xgb-regressor-fit rows ys #:sample-weight-eval-set (list ys))))

  (test-case "the other options of a fit"
    (check-both ("#:early-stopping-rounds needs an #:eval-set") #:early-stopping-rounds 3)
    (check-both ("the #:early-stopping-rounds argument of") #:early-stopping-rounds 0)
    (check-both ("the #:eval-metric argument of") #:eval-metric '())
    (check-both ("the #:verbose-eval argument of") #:verbose-eval 0)
    (check-both ("the #:missing argument of") #:missing "none"))

  (test-case "what is said once cannot be said in two places"
    (refused contract xgb-regressor-fit
             ("the #:params argument of" "learning-rate is there twice, as eta and learning_rate")
             (xgb-regressor-fit rows ys #:params '((eta . 0.1) (learning_rate . 0.1))))
    (refused contract xgb-classifier-params
             ("reg-lambda is there twice, as reg-lambda and reg_lambda")
             (xgb-classifier-params #:params '((reg-lambda . 1) ("reg_lambda" . 1))))
    (refused contract xgb-regressor-params ("max-leaves is there twice, as max_leaves and max-leaves")
             (xgb-regressor-params #:params '((max_leaves . 1) (max-leaves . 1))))
    (check-equal? (hash-ref (xgb-regressor-params #:multi-strategy 'multi_output_tree)
                            'multi-strategy)
                  'multi_output_tree)
    (refused contract xgb-regressor-params
             ("multi-strategy is there twice, as multi_strategy and multi-strategy")
             (xgb-regressor-params #:params '((multi_strategy . multi_output_tree)
                                              (multi-strategy . "multi_output_tree"))))
    (for ([(key sentence)
           (in-dict
            '((eval_metric . "eval_metric is not a hyperparameter here; use #:eval-metric")
              (early-stopping-rounds . "not a hyperparameter here; use #:early-stopping-rounds")
              (num_class . "num_class ")))])
      (define params (list (cons key 3)))
      (refused contract xgb-regressor-fit ("the #:params argument of" sentence)
               (xgb-regressor-fit rows ys #:params params))
      (refused contract xgb-classifier-params ("the #:params argument of" sentence)
               (xgb-classifier-params #:params params)))
    (refused contract xgb-classifier-fit ("num_class follows from the classes")
             (xgb-classifier-fit rows words #:params '((num_class . 3))))
    (refused contract xgb-classifier-fit
             ("the #:params argument of" "objective follows from the classes; use train for another")
             (xgb-classifier-fit rows words #:params '((objective . "binary:logitraw")))))

  (test-case "the other arguments of a fit are not hyperparameters"
    (for ([(key place)
           (in-dict
            '((missing . "#:missing") ("missing" . "#:missing") (sample_weight . "#:sample-weight")
              (eval-set . "#:eval-set") (sample-weight-eval-set . "#:sample-weight-eval-set")
              (ncol . "#:ncol") (columns . "#:columns") (categorical . "#:categorical")
              (enable_categorical . "#:categorical") (unseen-category . "#:unseen-category")
              (verbose . "#:verbose-eval") (verbose-eval . "#:verbose-eval")
              (num_boost_round . "#:n-estimators") (importance_type . "booster-feature-score")
              (base_margin . "dmatrix and train") (feature_weights . "dmatrix and train")
              (base-margin-eval-set . "dmatrix and train") (feature-types . "#:categorical")
              (callbacks . "train") (xgb_model . "train with #:from")))])
      (define sentence (format "~a is not a hyperparameter here; use ~a" key place))
      (for ([params (in-list (list (list (cons key -999)) (hash key "w") (list (cons key rows))))])
        (refused contract xgb-regressor-fit ("the #:params argument of" sentence)
                 (xgb-regressor-fit rows ys #:params params))
        (refused contract xgb-classifier-params ("the #:params argument of" sentence)
                 (xgb-classifier-params #:params params)))))

  (test-case "`train` and `cv` do not take the hyperparameters of a fit"
    (define sentence
      "this is for a fit, as xgb-regressor-fit; leave out n-estimators and each #f")
    (define set-but-one
      (xgb-regressor-params #:n-jobs 1 #:learning-rate 1 #:reg-alpha 0 #:reg-lambda 1))
    (define all-set
      (xgb-regressor-params #:params set-but-one
                            #:max-depth 1 #:min-child-weight 1 #:gamma 0 #:subsample 1
                            #:colsample-bytree 1 #:colsample-bynode 1
                            #:tree-method "hist" #:multi-strategy "one_output_per_tree"
                            #:device "cpu"))
    (check-false (memv #f (hash-values all-set)))
    (define only-strategy-unset
      (~> all-set (hash-remove 'n-jobs) (hash-set 'multi-strategy #f)))
    (for ([params (in-list (list (xgb-regressor-params) (xgb-classifier-params) set-but-one all-set
                                 (hash-remove set-but-one 'n-jobs) only-strategy-unset))])
      (refused contract train ("the #:params argument of" sentence)
               (train rows #:labels ys #:params params))
      (refused contract cv ("the #:params argument of" sentence)
               (cv rows #:labels ys #:params params)))
    ;; What XGBoost reads, or does not ask for.
    (define (trained-rounds params)
      (booster-boosted-rounds (train rows #:labels ys #:rounds 2 #:params params)))
    (define linear
      (~> set-but-one
          (hash-remove 'n-estimators)
          (hash-set* 'device "cpu" 'multi-strategy "one_output_per_tree" 'booster "gblinear"
                     'verbosity 0)))
    (check-equal? (trained-rounds linear) 2)
    (check-equal? (trained-rounds (hasheq 'n-estimators 5 'max_depth 1 'verbosity 0)) 2)
    (check-equal? (trained-rounds (hasheq 'n-jobs 1 'max-depth 1 'verbosity 0)) 2)
    (check-equal? (trained-rounds (hasheq 'validate_parameters #f 'verbosity 0)) 2))

  (test-case "a regressor has no ranking objective"
    (for ([objective (in-list '("rank:ndcg" rank:pairwise))])
      (define sentence
        (format "~s is a ranking objective, which a regressor cannot train" objective))
      (refused contract xgb-regressor-fit ("the #:objective argument of" sentence)
               (xgb-regressor-fit rows ys #:objective objective))
      (refused contract xgb-regressor-params ("the #:params argument of" "objective: ")
               (xgb-regressor-params #:params (list (cons 'objective objective))))))

  ;; For each hyperparameter, values just outside its bounds, and those at its bounds.
  (define bounds
    `((n-estimators (0 1.0 -1) (1))
      (learning-rate (-1e-9 "0.1" +nan.0 -inf.0 +inf.0) (0 1))
      (max-depth (-1 2.5) (0 2))
      (min-child-weight (-1e-9 +nan.0) (0 +inf.0))
      (gamma (-1e-9 +nan.0) (0 +inf.0))
      (subsample (-1e-9 1.000001 +nan.0) (1 0.5))
      (colsample-bytree (-1e-9 1.000001 +nan.0) (1 0.5))
      (colsample-bynode (-1e-9 1.000001 +nan.0) (1 0.5))
      (reg-alpha (-1e-9 +nan.0) (0))
      (reg-lambda (-1e-9 +nan.0) (0 +inf.0))
      (scale-pos-weight (-1e-9 +nan.0 +inf.0) (0))
      (n-jobs (-2 1.0) (-1 0 1))
      (random-state (-1 2147483648 #f) (0 2147483647))
      (tree-method ("gpu_hist" "histogram" 1) ("auto" hist "approx" exact))
      (multi-strategy ("multi" multi-output-tree 1)
                      ("one_output_per_tree" one_output_per_tree "multi_output_tree"
                                             multi_output_tree))
      (device ("cuda:x" "tpu" "my-cpu" 0) (cpu "cpu"))))

  (test-case "every hyperparameter has its bounds, as a keyword and in #:params"
    (check-equal? (list->seteq (dict-keys bounds)) (list->seteq (hash-keys (xgb-classifier-params))))
    (for ([row (in-list bounds)])
      (match-define (list key outside inside) row)
      (define argument (format "the #:~a argument of" key))
      (for ([value (in-list outside)])
        (check-refused 'contract 'xgb-classifier-fit (list argument)
                       (lambda ()
                         (define keyword (string->keyword (symbol->string key)))
                         (keyword-apply xgb-classifier-fit (list keyword) (list value)
                                        (list rows words))))
        (check-refused 'contract 'xgb-classifier-params
                       (list "the #:params argument of"
                             (case value
                               [(+nan.0) (format "(~a . +nan.0): a parameter cannot be NaN" key)]
                               [(+inf.0 -inf.0)
                                (format "(~a . ~a): this parameter cannot be infinite" key value)]
                               [else (format "~a: expected " key)]))
                       (lambda () (xgb-classifier-params #:params (list (cons key value))))))
      (for ([value (in-list inside)])
        (define params (dict-set '((n-estimators . 1) (verbosity . 0)) key value))
        (check-pred xgb-classifier-result? (xgb-classifier-fit rows words #:params params)))))

  (test-case "#:params is a hash or a list of pairs"
    (check-both ("the #:params argument of") #:params 3)
    (check-both ("the #:params argument of") #:params '((3 . 4)))
    (check-both ("the #:params argument of") #:params '(eta 0.1)))

  (test-case "XGBoost warns about a name that it does not know"
    (define lines '())
    (call-with-log-callback
     (lambda (line) (set! lines (cons line lines)))
     (lambda ()
       (xgb-regressor-fit rows ys #:n-estimators 1 #:params '((max_dept . 3) (verbosity . 1)))))
    (check-true (ormap (lambda (line) (regexp-match? #rx"max_dept.*not used" line)) lines)))

  (test-case "an error of XGBoost is the fit's"
    (check-exn #rx"^xgb-regressor-fit: .*reg:nothing"
               (lambda () (xgb-regressor-fit rows ys #:objective "reg:nothing")))
    (check-exn #rx"^xgb-regressor-fit: .*nothing"
               (lambda ()
                 (xgb-regressor-fit rows ys #:eval-metric "nothing"
                                    #:eval-set (list (cons rows ys)))))
    (check-refused 'contract 'booster->xgb-regressor-result '("the model is not trained")
                   (lambda () (booster->xgb-regressor-result (booster)))))

  (define regressor (xgb-regressor-fit rows ys #:params quiet))
  (define classifier (xgb-classifier-fit rows words #:params quiet))
  (define named (xgb-regressor-fit table "u" #:columns '("v") #:params quiet))

  (test-case "the features that are predicted from"
    (refused read xgb-regressor-predict
             ("X has no column that the model was trained with" "column: \"v\"")
             (xgb-regressor-predict named (dataset-table '("u") '((1.0)))))
    (refused read xgb-regressor-predict ("1" "2") (xgb-regressor-predict regressor '((1.0))))
    (refused read xgb-classifier-predict ("1" "2") (xgb-classifier-predict classifier '((1.0))))
    (refused read xgb-classifier-predict-proba ("1" "2")
             (xgb-classifier-predict-proba classifier '((1.0))))
    (refused contract xgb-regressor-predict ("the X argument of")
             (xgb-regressor-predict regressor (vector 1.0 2.0 3.0)))
    (for ([flat (in-list (list (f32vector 1.0 2.0 3.0) (flvector 1.0 2.0 3.0)))])
      (refused contract xgb-regressor-predict
               ("the X argument of" "3 values do not make rows of 2")
               (xgb-regressor-predict regressor flat)))
    (refused contract xgb-regressor-predict ("the X argument of")
             (xgb-regressor-predict regressor (dmatrix rows)))
    (refused contract xgb-regressor-predict ("the result argument of")
             (xgb-regressor-predict classifier rows)))

  (test-case "a result is made from a model of its own kind"
    (refused read booster->xgb-classifier-result ("the model is not a classifier" "kind: 'regressor")
             (booster->xgb-classifier-result (booster-of regressor)))
    (refused read booster->xgb-regressor-result ("the model is not a regressor" "kind: 'classifier")
             (booster->xgb-regressor-result (booster-of classifier))))

  (test-case "an objective that gives no probabilities makes no classifier"
    (for ([objective (in-list '("multi:softmax" "binary:logitraw" "reg:squarederror"))])
      (define b
        (train rows #:labels '(0 1 0 1) #:rounds 1 #:objective objective
               #:params (if (equal? objective "multi:softmax") '((num_class . 2)) '())))
      (refused read booster->xgb-classifier-result
               ("the model's objective does not give the probability of each class"
                (format "objective: ~s" objective))
               (booster->xgb-classifier-result b)))
    (define one-class
      (train rows #:labels '(0 0 0 0) #:rounds 1 #:objective "multi:softprob" #:num-class 1))
    (refused read booster->xgb-classifier-result
             ("the model does not choose one of several classes for each row" "outputs: 1")
             (booster->xgb-classifier-result one-class))
    (define ranked
      (train (dmatrix rows #:labels '(0 1 0 1) #:group '(2 2)) #:rounds 1 #:objective "rank:ndcg"))
    (refused read booster->xgb-regressor-result ("the model is not a regressor" "rank:ndcg")
             (booster->xgb-regressor-result ranked))))
