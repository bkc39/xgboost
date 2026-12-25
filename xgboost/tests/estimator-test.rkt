#lang racket/base

;; The estimators: what a fit trains, and what its result predicts.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector list->f32vector)
           (only-in json string->jsexpr)
           (only-in polars dataframe series)
           (only-in racket/dict dict-keys dict-ref dict-set in-dict)
           (only-in racket/list append* argmax index-of last make-list remove-duplicates)
           (only-in racket/match match match-define)
           (only-in racket/port with-output-to-string)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "categorical-table.rkt"
           "estimator-data.rkt"
           "input-kinds.rkt")

  (define regressor (xgb-regressor-fit X numbers #:params quiet))
  (define classifier (xgb-classifier-fit X labels #:params quiet))
  (define results (list regressor classifier))

  (define names (column-names X))

  ;; Each column by its name, as `columns->table` takes them.
  (define (columns rows)
    (for/list ([name (in-list names)] [cells (in-list (apply map list rows))])
      (cons name cells)))

  (define binary-labels (map (lambda (label) (if (equal? label "low") "no" "yes")) labels))
  (define codes (map (lambda (label) (index-of classes label)) labels))

  (define hyperparameters
    (hasheq 'learning-rate 0.4 'max-depth 3 'min-child-weight 0.5 'gamma 0.01 'subsample 0.8
            'colsample-bytree 0.7 'colsample-bynode 0.9 'reg-alpha 0.1 'reg-lambda 0.5
            'tree-method "approx" 'device "cpu" 'n-jobs 1 'random-state 3))

  (define sent
    '((learning_rate . 0.4) (max_depth . 3) (min_child_weight . 0.5) (gamma . 0.01)
      (subsample . 0.8) (colsample_bytree . 0.7) (colsample_bynode . 0.9) (reg_alpha . 0.1)
      (reg_lambda . 0.5) (tree_method . "approx") (device . "cpu") (nthread . 1) (seed . 3)))

  (test-case "a regressor is `train` with the same parameters"
    (define weights (for/list ([i (in-range 90)]) (add1 (modulo i 3))))
    (define fitted
      (xgb-regressor-fit X numbers
                         #:n-estimators 7
                         #:params hyperparameters
                         #:sample-weight weights))
    (define trained
      (train X #:labels numbers #:weights weights #:rounds 7
             #:params `((objective . "reg:squarederror") ,@sent)))
    (check-equal? (xgb-regressor-predict fitted X-test) (predict trained X-test)))

  (test-case "a classifier is `train` with the codes of its classes"
    (define trained
      (train X #:labels codes #:rounds 7
             #:params `((objective . "multi:softprob") (num_class . 3) ,@sent)))
    (define fitted (xgb-classifier-fit X labels #:n-estimators 7 #:params hyperparameters))
    (check-equal? (xgb-classifier-predict-proba fitted X-test) (predict trained X-test))
    (define high (map (lambda (label) (equal? label "high")) labels))
    (define trained-binary
      (train X #:labels (map (lambda (high?) (if high? 0 1)) high) #:rounds 7
             #:params `((objective . "binary:logistic") (scale_pos_weight . 2) ,@sent)))
    (define binary
      (xgb-classifier-fit X (map (lambda (high?) (if high? "a" "b")) high)
                          #:n-estimators 7
                          #:scale-pos-weight 2
                          #:params hyperparameters))
    (check-equal? (map last (xgb-classifier-predict-proba binary X-test))
                  (predict trained-binary X-test)))

  ;; Every value in the JSON of a configuration that has the name `key`.
  (define (config-values config key)
    (match config
      [(? hash?)
       (for*/list ([(own-key value) (in-hash config)]
                   [found (in-list (if (eq? own-key key) (list value) (config-values value key)))])
         found)]
      [(? list?) (append* (map (lambda (part) (config-values part key)) config))]
      [_ '()]))

  (define (configured result key)
    (match (~> result booster-of booster-config string->jsexpr (config-values key))
      [(cons (? string? value) _) (or (string->number value) value)]
      [_ #f]))

  (define-check (check-configured result key expected)
    (define value (configured result key))
    (unless (if (number? expected) (< (abs (- value expected)) 1e-6) (equal? value expected))
      (with-check-info (['parameter key] ['value value] ['expected expected])
        (fail-check))))

  (test-case "every hyperparameter reaches XGBoost by its name there"
    (define fitted
      (xgb-regressor-fit X numbers #:objective "reg:absoluteerror" #:n-estimators 2
                         #:params hyperparameters))
    (check-configured fitted 'objective "reg:absoluteerror")
    (check-equal? (booster-boosted-rounds (booster-of fitted)) 2)
    (for ([(key value) (in-dict sent)])
      (check-configured fitted key value))
    (define weighted
      (xgb-classifier-fit X binary-labels #:scale-pos-weight 2.5 #:params quiet))
    (check-configured weighted 'scale_pos_weight 2.5))

  (test-case "the hash of the hyperparameters makes the same fit"
    (define given-keywords
      (list (xgb-regressor-params #:learning-rate 0.4 #:params '((max_leaves . 8)))
            (xgb-classifier-params #:n-estimators 5 #:reg-lambda 0 #:params (hash "eta" 0.2))))
    (for ([params (in-list (append given-keywords
                                   (list (xgb-regressor-params) (xgb-classifier-params))))]
          [again (in-list (list xgb-regressor-params xgb-classifier-params
                                xgb-regressor-params xgb-classifier-params))])
      (check-pred immutable? params)
      (check-true (hash-eq? params))
      (check-equal? (again #:params params) params))
    (define by-hash
      (xgb-regressor-fit X numbers
                         #:params (xgb-regressor-params #:learning-rate 0.4 #:n-estimators 6
                                                        #:params '((max_leaves . 3)))))
    (define by-keywords
      (xgb-regressor-fit X numbers #:learning-rate 0.4 #:n-estimators 6
                         #:params '(("max-leaves" . 3))))
    (check-configured by-hash 'max_leaves 3)
    (check-equal? (xgb-regressor-predict by-hash X-test) (xgb-regressor-predict by-keywords X-test)))

  (test-case "a keyword wins over #:params, and #:params over a default"
    (define params
      (xgb-regressor-params #:learning-rate 0.4 #:max-depth #f #:random-state 0
                            #:params '((eta . 0.1) (max_depth . 9) ("lambda" . 3) (n-estimators . 4)
                                                   (seed . 5))))
    (check-equal? (hash-ref params 'learning-rate) 0.4)
    (check-equal? (hash-ref params 'max-depth) #f)
    (check-equal? (hash-ref params 'reg-lambda) 3)
    (check-equal? (hash-ref params 'n-estimators) 4)
    (check-false (hash-has-key? params 'eta))
    (check-equal? (hash-ref params 'random-state) 0)
    (check-equal? (hash-ref (xgb-regressor-params #:params '((seed . 5))) 'random-state) 5)
    (define fitted
      (xgb-regressor-fit X numbers #:learning-rate 0.4 #:n-estimators 1
                         #:params '((eta . 0.1) (seed . 5) (min_split_loss . 0.5) (nthread . 1)
                                                (alpha . 0.25) ("lambda" . 3))))
    (for ([(key value) (in-dict '((learning_rate . 0.4) (seed . 5) (gamma . 0.5) (nthread . 1)
                                                        (reg_alpha . 0.25) (reg_lambda . 3)))])
      (check-configured fitted key value)))

  (test-case "the other name of a hyperparameter is the hyperparameter"
    (for ([(alias key) (in-dict '((eta . learning-rate) (min_split_loss . gamma)
                                                        (alpha . reg-alpha)
                                                        (lambda . reg-lambda)
                                                        (nthread . n-jobs)
                                                        (seed . random-state)))])
      (check-equal? (xgb-regressor-params #:params (list (cons alias 1)))
                    (xgb-regressor-params #:params (list (cons key 1))))))

  (test-case "another objective may give a list for each row"
    (define result
      (xgb-regressor-fit X numbers #:objective 'reg:quantileerror
                         #:params `((quantile_alpha . "[0.2,0.8]") ,@quiet)))
    (check-equal? (map length (xgb-regressor-predict result X-test)) (make-list 40 2)))

  (test-case "every form of the data gives the same fit and predictions"
    (for ([kind (in-list data-kinds)])
      (define-values (data ncol) (kind-input kind X))
      (define-values (rows _) (kind-input kind X-test))
      (with-check-info (['kind (kind-name kind)])
        (for ([expected (in-list results)]
              [fitted (in-list (list (xgb-regressor-fit data numbers #:ncol ncol #:params quiet)
                                     (xgb-classifier-fit data labels #:ncol ncol #:params quiet)))])
          (check-equal? (predict-with fitted rows) (predict-with expected X-test))))))

  (test-case "columns are found by name, and others are ignored"
    (define fitted (xgb-regressor-fit (columns->table (columns X)) numbers #:params quiet))
    (define expected (xgb-regressor-predict regressor X-test))
    (define others `(("note" ,@(make-list 40 "x")) ,@(reverse (columns X-test))))
    (check-equal? (xgb-regressor-predict fitted (columns->table others)) expected)
    (check-equal? (xgb-regressor-predict fitted (columns->dataframe others 'string)) expected)
    (check-equal? (xgb-regressor-predict fitted X-test) expected))

  (define (weights-of rows)
    (for/list ([i (in-range (length rows))]) (+ 1.0 (modulo i 4))))

  (define (labeled rows y)
    (columns->table `(("y" ,@y) ,@(columns rows) ("weight" ,@(weights-of rows)))))

  (test-case "y and the weights may be columns, which are no features"
    (define expected
      (xgb-regressor-fit X numbers #:sample-weight (weights-of X) #:params quiet
                         #:eval-set (list (cons X-test numbers-test))
                         #:sample-weight-eval-set (list (weights-of X-test))
                         #:verbose-eval #f))
    (define fitted
      (xgb-regressor-fit (labeled X numbers) "y" #:sample-weight 'weight #:params quiet
                         #:eval-set (list (cons (labeled X-test numbers-test) 'y))
                         #:sample-weight-eval-set '("weight")
                         #:verbose-eval #f))
    (check-equal? (booster-feature-names (booster-of fitted)) names)
    (check-equal? (xgb-regressor-result-n-features-in fitted) 3)
    (check-equal? (booster-eval-history (booster-of fitted))
                  (booster-eval-history (booster-of expected)))
    (check-equal? (xgb-regressor-predict fitted (labeled X-test numbers-test))
                  (xgb-regressor-predict expected X-test))
    (define classified (xgb-classifier-fit (labeled X labels) "y" #:columns names #:params quiet))
    (check-equal? (xgb-classifier-predict classified (labeled X-test numbers-test))
                  (xgb-classifier-predict classifier X-test)))

  (test-case "an evaluation set is read as the training data"
    (define (history data eval-X)
      (~> (xgb-regressor-fit data numbers #:params quiet #:verbose-eval #f
                             #:eval-set (list (cons data numbers) (cons eval-X numbers-test)))
          booster-of
          booster-eval-history))
    (define expected (history X X-test))
    (check-equal? (dict-keys expected) '("validation_0" "validation_1"))
    (check-equal? (history X (list->f32vector (append* X-test))) expected)
    (define table (columns->table (columns X)))
    (define reordered `(("note" ,@(make-list 40 "x")) ,@(reverse (columns X-test))))
    (check-equal? (history table (columns->table reordered)) expected)
    (check-equal? (history table (columns->dataframe reordered 'string)) expected))

  (test-case "the weights of an evaluation set are its own"
    (define history
      (~> (xgb-regressor-fit X numbers #:params quiet #:verbose-eval #f
                             #:sample-weight (weights-of X)
                             #:eval-set (list (cons X-test numbers-test) (cons X-test numbers-test))
                             #:sample-weight-eval-set (list #f (weights-of X-test)))
          booster-of
          booster-eval-history))
    (define (scored weights set)
      (define data (dmatrix X-test #:labels numbers-test #:weights weights))
      (~> (train (dmatrix X #:labels numbers #:weights (weights-of X))
                 #:rounds 6 #:params '((max_depth . 2)) #:evals (list (cons set data))
                 #:verbose-eval #f)
          booster-eval-history))
    (check-equal? history
                  (append (scored #f "validation_0")
                          (scored (weights-of X-test) "validation_1"))))

  (test-case "columns of text are categories"
    (define table (columns->table toy))
    (define pink (columns->table '(("size" 1.0) ("color" "pink"))))
    (define params '((max_depth . 2) (min_child_weight . 0)))
    (define fitted
      (xgb-regressor-fit table toy-labels #:categorical #t #:params params #:n-estimators 6
                         #:unseen-category 'missing
                         #:eval-set (list (cons pink '(1.0)))
                         #:verbose-eval #f))
    (define trained
      (train table #:labels toy-labels #:categorical #t #:rounds 6 #:params params))
    (check-equal? (xgb-regressor-predict fitted table) (predict trained table))
    (check-equal? (xgb-regressor-predict fitted pink #:unseen-category 'missing)
                  (predict trained '((+nan.0 1.0)) #:validate-features? #f)))

  (test-case "labels may be a column of text of the table"
    (define sold
      (columns->table (dict-set toy "sold" (append* (make-list 4 '("yes" "no" "no"))))))
    (define fitted (xgb-classifier-fit sold "sold" #:categorical #t #:params quiet))
    (check-equal? (xgb-classifier-result-classes fitted) '("no" "yes"))
    (check-equal? (booster-feature-names (booster-of fitted)) '("color" "size"))
    (check-equal? (length (xgb-classifier-predict fitted sold)) 12))

  (define probabilities (xgb-classifier-predict-proba classifier X-test))
  (define predicted (xgb-classifier-predict classifier X-test))

  (test-case "the kind of the labels does not change the model"
    (for ([kind-classes (in-list (list '(-5 0 7) '(a b c) (list 1 2 (expt 10 30)) '("é" "λ" "→")
                                       '("Z" "a" "b") '(Z a b)))])
      (define fitted (xgb-classifier-fit X (relabel kind-classes) #:params quiet))
      (check-equal? (xgb-classifier-result-classes fitted) kind-classes)
      (check-equal? (xgb-classifier-predict-proba fitted X-test) probabilities)
      (check-equal? (xgb-classifier-predict fitted X-test)
                    (for/list ([class (in-list predicted)])
                      (list-ref kind-classes (index-of classes class))))))

  (test-case "labels may be a vector, a series or a column of a DataFrame"
    (define frame
      (dataframe (append (for/list ([(name cells) (in-dict (columns X))])
                           (series cells #:name name))
                         (list (series labels #:name "y" #:dtype 'categorical)))))
    (for ([fitted (in-list
                   (list (xgb-classifier-fit X (list->vector labels) #:params quiet)
                         (xgb-classifier-fit X (series labels) #:params quiet)
                         (xgb-classifier-fit X (series labels #:dtype 'categorical) #:params quiet)
                         (xgb-classifier-fit frame "y" #:params quiet)))])
      (check-equal? (xgb-classifier-result-classes fitted) classes)
      (check-equal? (xgb-classifier-predict fitted X-test) predicted))
    (define integers (xgb-classifier-fit X (series codes) #:params quiet))
    (check-equal? (xgb-classifier-result-classes integers) '(0 1 2)))

  (test-case "a predicted class is the most probable one"
    (check-equal? (xgb-classifier-result-classes classifier) classes)
    (check-equal? (length predicted) 40)
    (check-equal? (sort (remove-duplicates predicted) string<?) classes)
    (for ([row (in-list probabilities)] [class (in-list predicted)])
      (check-equal? (length row) 3)
      (check-equal? class (argmax (lambda (each) (list-ref row (index-of classes each))) classes))))

  (test-case "two classes have two probabilities, which sum to 1"
    (define fitted (xgb-classifier-fit X binary-labels #:params quiet))
    (define rows (xgb-classifier-predict-proba fitted X-test))
    (check-equal? (length rows) 40)
    (check-equal? (map last rows) (predict (booster-of fitted) X-test))
    (for ([row (in-list rows)] [class (in-list (xgb-classifier-predict fitted X-test))])
      (match-define (list no yes) row)
      (check-equal? (+ no yes) 1.0)
      (check-equal? class (if (> yes 0.5) "yes" "no"))))

  (test-case "the first of two equally probable classes is predicted"
    (define fitted (xgb-classifier-fit '((1.0) (1.0) (1.0) (1.0)) '("b" "a" "a" "b") #:params quiet))
    (check-equal? (xgb-classifier-predict-proba fitted '((1.0))) '((0.5 0.5)))
    (check-equal? (xgb-classifier-predict fitted '((1.0))) '("a")))

  (define noisy
    (for/list ([number (in-list numbers-test)] [i (in-naturals)])
      (+ number (if (even? i) 0.6 -0.6))))

  (define (fit-stopping . params)
    (xgb-regressor-fit X numbers
                       #:n-estimators 60
                       #:params params
                       #:eval-set (list (cons X-test noisy))
                       #:early-stopping-rounds 3
                       #:verbose-eval #f))

  (test-case "a fit that stopped early predicts up to its best round"
    (define fitted (fit-stopping))
    (define b (booster-of fitted))
    (define best (booster-best-iteration b))
    (check-equal? (booster-boosted-rounds b) (+ best 4))
    (check-equal? (xgb-regressor-predict fitted X-test) (predict b X-test #:iteration-range 'best))
    (check-not-equal? (xgb-regressor-predict fitted X-test) (predict b X-test)))

  (test-case "a gblinear model predicts with its last round"
    (define fitted (fit-stopping '(booster . gblinear) '(eta . 1) '(nthread . 1)))
    (define b (booster-of fitted))
    (check-true (< (booster-best-iteration b) (sub1 (booster-boosted-rounds b))))
    (check-equal? (xgb-regressor-predict fitted X-test) (predict b X-test)))

  (test-case "a dart model predicts in place, as Python's classes"
    (define dart '((booster . dart) (rate_drop . 1) (nthread . 1)))
    (define regressor (xgb-regressor-fit X numbers #:n-estimators 12 #:params dart))
    (define b (booster-of regressor))
    (check-equal? (xgb-regressor-predict regressor X-test) (inplace-predict b X-test))
    (check-not-equal? (xgb-regressor-predict regressor X-test) (predict b X-test))
    (define classifier (xgb-classifier-fit X labels #:n-estimators 12 #:params dart))
    (check-equal? (xgb-classifier-predict-proba classifier X-test)
                  (inplace-predict (booster-of classifier) X-test)))

  (test-case "a slice before the best round predicts with all its rounds"
    (define b (booster-of (fit-stopping)))
    (define slice (booster-slice b 0 2))
    (check-equal? (xgb-regressor-predict (booster->xgb-regressor-result slice) X-test)
                  (predict b X-test #:iteration-range '(0 . 2))))

  (test-case "a best round that the model does not have is ignored"
    (define fitted (xgb-regressor-fit X numbers #:params quiet))
    (define b (booster-of fitted))
    (define expected (predict b X-test))
    (for ([round (in-list '("6" "40"))])
      (booster-set-attr! b "best_iteration" round)
      (check-equal? (xgb-regressor-predict fitted X-test) expected)))

  (test-case "early stopping goes by the last metric of the last set"
    (define (fit-with-metrics . metrics)
      (~> (xgb-classifier-fit X labels #:n-estimators 40
                              #:eval-metric metrics
                              #:early-stopping-rounds 3
                              #:eval-set (list (cons X labels) (cons X-test predicted))
                              #:verbose-eval #f)
          booster-of))
    (define b (fit-with-metrics "mlogloss" 'merror))
    (define scores (~> b booster-eval-history (dict-ref "validation_1") (dict-ref "merror")))
    (check-equal? (booster-best-score b) (apply min scores)))

  (test-case "the scores are printed as `train` prints them"
    (define (printed verbose-eval)
      (with-output-to-string
        (lambda ()
          (xgb-regressor-fit X numbers #:n-estimators 4 #:verbose-eval verbose-eval
                             #:eval-set (list (cons X numbers))))))
    (define (lines text)
      (regexp-match* #px"(?m:^\\[[0-9]+\\]\tvalidation_0-rmse:)" text))
    (check-equal? (length (lines (printed #t))) 4)
    (check-equal? (length (lines (printed 2))) 3)
    (check-equal? (printed #f) ""))

  (test-case "a result prints its features and classes"
    (check-equal? (format "~a" regressor) "#<xgb-regressor-result: 3 features>")
    (check-equal? (format "~s" classifier) "#<xgb-classifier-result: 3 features, 3 classes>")
    (define small (xgb-regressor-fit '((1.0) (2.0)) '(1 2) #:params quiet))
    (check-equal? (format "~v" small) "#<xgb-regressor-result: 1 feature>"))

  ;; A booster with a new seed uses it for all boosters, when it is next asked for something.
  (test-case "to print a result does not change the rows that are sampled"
    (define dtrain (dmatrix X #:labels numbers))
    (define printed (list (xgb-regressor-fit X numbers #:params quiet)
                          (xgb-classifier-fit X labels #:params quiet)))
    (define (grow! show)
      (define b (train dtrain #:rounds 0 #:params '((subsample . 0.5))))
      (for ([round (in-range 6)])
        (for ([result (in-list printed)])
          (booster-set-param! (booster-of result) 'seed (+ round 1))
          (show result))
        (booster-update-one-iter! b round dtrain))
      (predict b X-test))
    (check-equal? (grow! (lambda (result) (format "~a" result))) (grow! void))
    (check-not-equal? (grow! (lambda (result) (booster-config (booster-of result)))) (grow! void)))

  (test-case "importances are the shares of the gain"
    (for ([importances (in-list (list (xgb-regressor-result-feature-importances regressor)
                                      (xgb-classifier-result-feature-importances classifier)))])
      (check-equal? (length importances) 3)
      (check-= (apply + importances) 1.0 1e-6)))

  (define (importances-of rows y . params)
    (xgb-regressor-result-feature-importances
     (xgb-regressor-fit rows y #:n-estimators 4 #:params params)))

  (test-case "a feature without a split has no importance"
    (define rows (for/list ([row (in-list X)]) (cons 1.0 row)))
    (check-equal? (importances-of rows numbers) (cons 0.0 (importances-of X numbers)))
    (check-equal? (importances-of '((1.0 1.0) (1.0 1.0)) '(1 2)) '(0.0 0.0)))

  (test-case "importances do not depend on the names of the features"
    (define renamed
      (for/list ([(_ cells) (in-dict (columns X))] [name (in-list '("f2" "f0" "f1"))])
        (cons name cells)))
    (check-equal? (importances-of (columns->table renamed) numbers) (importances-of X numbers)))

  (test-case "a gblinear model has the share of each weight, of several classes by class"
    (define linear '((booster . gblinear) (nthread . 1) (updater . coord_descent)))
    (check-= (apply + (apply importances-of X numbers linear)) 1.0 1e-6)
    (define fitted (xgb-classifier-fit X labels #:n-estimators 4 #:params linear))
    (define importances (xgb-classifier-result-feature-importances fitted))
    (check-equal? (map length importances) '(3 3 3))
    (check-= (apply + (append* importances)) 1.0 1e-6)))
