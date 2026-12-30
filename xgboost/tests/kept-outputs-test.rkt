#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/match match-define)
           (only-in racket/string string-replace)
           rackunit
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-load-json-config!
                               booster-set-param!
                               booster-set-params!))
           "../main.rkt"
           (only-in "estimator-data.rkt" X numbers)
           (only-in "log-lines.rkt" call-with-log-callback)
           "refusal.rkt")

  (define dm (dmatrix X #:labels numbers))
  (define classes
    (dmatrix X #:labels (for/list ([i (in-range (dmatrix-rows dm))]) (modulo i 3))))
  (define sides (dmatrix X #:labels (for/list ([i (in-range (dmatrix-rows dm))]) (modulo i 2))))

  (define (fit objective #:rounds [rounds 3] #:data [data dm] . params)
    (train data
           #:objective objective
           #:rounds rounds
           #:max-depth 2
           #:params (cons '(verbosity . 0) params)))

  (define (expectiles [alphas '(0.1 0.5 0.9)] #:rounds [rounds 3])
    (fit "reg:expectileerror" (cons 'expectile_alpha alphas) #:rounds rounds))
  (define (quantiles [alphas '(0.1 0.5 0.9)])
    (fit "reg:quantileerror" (cons 'quantile_alpha alphas)))
  (define (squared . params) (apply fit "reg:squarederror" params))
  (define (normal) (fit "reg:normal"))
  (define (three-classes [rounds 3])
    (fit "multi:softprob" '(num_class . 3) #:data classes #:rounds rounds))
  (define (two-classes) (fit "binary:logistic" #:data sides))
  (define two-targets
    (dmatrix X #:labels (for/list ([y (in-list numbers)]) (list y (- y)))))
  (define (two-labels . params)
    (apply fit "reg:squarederror" #:data two-targets params))
  (define (one-tree)
    (two-labels '(multi_strategy . "multi_output_tree")))

  (define (reread model)
    (model-bytes->booster (booster->model-bytes model)))

  (define (check-unchanged model change!)
    (define bytes (booster->model-bytes model))
    (define predictions (predict model X))
    (define globals (xgboost-global-config))
    (change!)
    (check-equal? (predict model (dmatrix X)) predictions)
    (check-equal? (predict model X) predictions)
    (check-equal? (booster->model-bytes model) bytes)
    (check-equal? (predict (model-bytes->booster bytes) X) predictions)
    (check-equal? (xgboost-global-config) globals))

  ;; Checks that `change!` is refused by `who` and leaves the model as it was.
  (define (check-kept who model outputs new-outputs change!)
    (check-unchanged
     model
     (lambda ()
       (check-refused 'read who
                      (list "the parameters give another number of outputs than the model has"
                            (format "outputs of the model: ~a\n" outputs)
                            (regexp (format "outputs of the parameters: ~a$" new-outputs)))
                      (lambda () (change! model))))))

  (define (check-error-keeps model pattern change!)
    (check-unchanged model (lambda () (check-exn pattern (lambda () (change! model))))))

  (define ((setting key value) model)
    (booster-set-param! model key value))

  (define ((continuing #:data [data dm] #:rounds [rounds 0] . params) model)
    (train data #:from model #:rounds rounds #:params params))

  (define (config-with alphas)
    (string-replace (booster-config (expectiles '(0.2 0.8))) "[2E-1,8E-1]" alphas))

  (test-case "a trained model keeps its number of alphas, whatever their form"
    (for* ([(alphas n) (in-hash (hash '(0.1 0.9) 2
                                      "[0.1,0.9]" 2
                                      "(0.1, 0.9)" 2
                                      0.5 1
                                      "0.5" 1
                                      '(0.1 0.2 0.3 0.9) 4))]
           [(model key) (in-hash (hash (expectiles) 'expectile_alpha
                                       (quantiles) "quantile_alpha"
                                       (model-bytes->booster (booster->model-bytes (expectiles)))
                                       'expectile-alpha
                                       (bytes->booster (booster->bytes (expectiles)))
                                       '#:expectile_alpha))])
      (with-check-info (['alphas alphas] ['key key])
        (check-kept 'booster-set-param! model 3 n (setting key alphas))
        (check-kept 'train model 3 n (continuing (cons key alphas)))
        (check-kept 'train model 3 n (continuing (cons key alphas) #:rounds 2)))))

  (test-case "every other way to change the parameters of a trained model"
    (define model (expectiles))
    (check-kept 'train model 3 2
                (lambda (b)
                  (train X #:labels numbers #:from b #:params (hash 'expectile_alpha '(0.1 0.9)))))
    (check-kept 'booster-set-config! model 3 2
                (lambda (b) (booster-set-config! b (config-with "[1E-1,9E-1]"))))
    (check-kept 'booster-load-json-config! model 3 1
                (lambda (b) (foreign:booster-load-json-config! b (config-with "[1E-1]"))))
    (check-kept 'booster-set-param! model 3 2
                (lambda (b) (foreign:booster-set-param! b "expectile_alpha" "[0.1,0.9]")))
    (check-kept 'booster-set-params! model 3 2
                (lambda (b)
                  (foreign:booster-set-params! b '(("eta" . "0.1")
                                                   ("expectile_alpha" . "[0.1,0.9]")))))
    (define hook
      (training-callback #:after-iteration
                         (lambda (b _round _scores) (booster-set-param! b 'expectile_alpha 0.5))))
    (check-refused 'read 'booster-set-param! '("outputs of the model: 3")
                   (lambda ()
                     (train dm
                            #:objective "reg:expectileerror"
                            #:params '((expectile_alpha 0.1 0.5 0.9))
                            #:callbacks (list hook))))
    (define fitted
      (xgb-regressor-result-booster
       (xgb-regressor-fit X numbers
                          #:n-estimators 2
                          #:objective "reg:expectileerror"
                          #:params '((expectile_alpha 0.1 0.5 0.9)))))
    (check-kept 'train fitted 3 2 (continuing '(expectile_alpha 0.1 0.9)))
    (check-kept 'booster-set-param! (booster-slice model 0 2) 3 2
                (setting 'expectile_alpha '(0.1 0.9)))
    (booster-update-one-iter! model 3 dm)
    (check-kept 'booster-set-param! model 3 2 (setting 'expectile_alpha '(0.1 0.9))))

  (test-case "alphas of the same number change the next round alone"
    (define (next-round alphas change!)
      (define model (expectiles))
      (define before (predict model dm))
      (change! model alphas)
      (check-equal? (predict model dm) before)
      (booster-update-one-iter! model 3 dm)
      (predict model dm))
    (define (set! model alphas)
      (booster-set-param! model 'expectile_alpha alphas))
    (define unchanged (next-round '() void))
    (check-equal? (next-round '(0.1 0.5 0.9) set!) unchanged)
    (define changed (next-round '(0.2 0.5 0.9) set!))
    (check-not-equal? changed unchanged)
    (define (set-config! model alphas)
      (booster-set-config! model (string-replace (booster-config model) "[1E-1,5E-1,9E-1]" alphas)))
    (check-equal? (next-round "[2E-1,5E-1,9E-1]" set-config!) changed)
    (check-equal? (predict (train dm
                                  #:from (expectiles)
                                  #:rounds 1
                                  #:params '((expectile_alpha 0.2 0.5 0.9)))
                           dm)
                  changed))

  (test-case "a trained model keeps its number of classes and labels"
    (for ([entry (in-list `((,squared 1 "2 classes" num_class 2)
                            (,squared 1 2 num_target "2")
                            (,two-classes 1 "3 classes" num_class 3)
                            (,three-classes "3 classes" "2 classes" num_class 2)
                            (,three-classes "3 classes" "4 classes" num_class 4)
                            (,expectiles 3 "3 classes" num_class 3)
                            (,three-classes "3 classes" "3 classes of 3 labels" num_target 3)
                            (,expectiles 3 2 num_target 2)
                            (,two-labels 2 3 num_target 3)
                            (,two-labels 2 "3 classes" num_class 3)
                            (,one-tree 2 3 num_target 3)))])
      (match-define (list make outputs new-outputs key value) entry)
      (with-check-info (['key key] ['value value])
        (check-kept 'booster-set-param! (make) outputs new-outputs (setting key value))))
    (check-kept 'train (two-classes) 1 "3 classes"
                (continuing #:data sides '(objective . "multi:softprob") '(num_class . 3))))

  (test-case "a trained model takes no objective with other outputs"
    (for ([make (in-list (list squared expectiles three-classes))]
          [outputs (in-list '(1 3 "3 classes"))])
      (check-kept 'booster-set-param! (make) outputs 2 (setting 'objective "reg:normal")))
    (check-kept 'train (expectiles) 3 2
                (continuing '(objective . "reg:quantileerror") '(quantile_alpha 0.1 0.9)))
    (for ([make (in-list (list two-labels one-tree))])
      (check-kept 'train (make) 2 3
                  (continuing #:data two-targets
                              '(objective . "reg:quantileerror")
                              '(quantile_alpha 0.1 0.5 0.9))))
    (check-kept 'train (squared) 1 3
                (continuing '(objective . "reg:expectileerror") '(expectile_alpha 0.1 0.5 0.9)))
    (check-kept 'train (three-classes) "3 classes" 3
                (continuing '(objective . "reg:quantileerror") '(quantile_alpha 0.1 0.5 0.9)))
    (check-kept 'train (expectiles) 3 "3 classes"
                (continuing '(objective . "multi:softprob") '(num_class . 3))))

  (test-case "an objective with a number for each label takes no classes, alphas or variance"
    (for ([make (in-list (list normal expectiles quantiles three-classes))]
          [outputs (in-list '(2 3 3 "3 classes"))])
      (check-kept 'booster-set-param! (make) outputs 1 (setting 'objective "reg:squarederror"))
      (check-kept 'train (make) outputs 1 (continuing '(objective . "reg:absoluteerror")))))

  (test-case "an objective with the same outputs, and parameters that change none"
    (check-equal? (predictions-shape
                   (predict ((continuing '(objective . "reg:quantileerror")
                                         '(quantile_alpha 0.1 0.5 0.9)
                                         #:rounds 1)
                             (expectiles))
                            dm
                            #:as 'predictions))
                  (list (dmatrix-rows dm) 3))
    (for ([entry (in-list `((,(three-classes) objective "multi:softmax")
                            (,(fit "reg:expectileerror" '(expectile_alpha . 0.5))
                             objective "reg:squarederror")
                            (,(normal) objective "reg:normal")
                            (,(squared) base_score 3)
                            (,(quantiles) base_score (1 2 3))
                            (,(squared) num_class 1)
                            (,(two-labels) base_score (1 2))
                            (,(two-labels) objective "reg:absoluteerror")
                            (,(two-labels) num_target 2)
                            (,(reread (one-tree)) multi_strategy "multi_output_tree")
                            (,(squared) expectile_alpha (0.1 0.9))
                            (,(quantiles) max_depth 3)))])
      (match-define (list model key value) entry)
      (check-not-exn (lambda () (booster-set-param! model key value)))))

  (test-case "without rounds the number of classes may change, that of alphas not"
    (define model (fit "reg:squarederror" #:data classes #:rounds 0))
    (booster-set-param! model 'num_class 3)
    (booster-set-param! model 'objective "multi:softprob")
    (booster-update-one-iter! model 0 classes)
    (check-equal? (length (car (predict model classes))) 3)
    (check-kept 'booster-set-param! (expectiles #:rounds 0) 3 2
                (setting 'expectile_alpha '(0.1 0.9)))
    (define untrained (booster))
    (booster-set-param! untrained 'num_class 4)
    (booster-set-param! untrained 'num_class 3)
    (booster-set-param! untrained 'objective "multi:softprob")
    (booster-update-one-iter! untrained 0 classes)
    (check-equal? (length (car (predict untrained classes))) 3))

  (define counts
    (dmatrix X #:labels (for/list ([i (in-range (dmatrix-rows dm))]) (modulo i 5))))
  (define many-alphas
    (for/list ([i (in-range 1 401)])
      (/ i 401)))

  (define ((setting-all params) model)
    (foreign:booster-set-params! model params))

  (define error-of-set #rx"^booster-set-params?!: FFI call failed")

  (test-case "a parameter that XGBoost refuses leaves a model of any kind as it was"
    (for* ([make (in-list (list squared
                                quantiles
                                three-classes
                                (lambda () (quantiles many-alphas))
                                (lambda () (fit "multi:softprob" #:data classes
                                                '(num_class . 3)
                                                '(multi_strategy . "multi_output_tree")))
                                two-labels
                                one-tree
                                (lambda () (squared '(booster . "gblinear")))
                                (lambda () (squared '(booster . "dart") '(rate_drop . 0.5)))
                                (lambda () (squared '(num_parallel_tree . 3)))
                                (lambda () (expectiles #:rounds 0))
                                (lambda () (three-classes 0))))]
           [model (in-list (list (make) (reread (make))))]
           [params (in-list '((("base_score" . "[1,2,3,4]"))
                              (("base_score" . "inf"))
                              (("objective" . "reg:nothing"))
                              (("eval_metric" . "nothing"))
                              (("device" . "nothing"))
                              (("eta" . "-1"))
                              (("base_score" . "0.25") ("eta" . "-1") ("verbosity" . "0"))
                              (("base_score" . "0.25") ("verbosity" . "9"))))])
      (with-check-info (['params params])
        (check-error-keeps model error-of-set (setting-all params)))))

  (test-case "a parameter that XGBoost refuses once it has changed the objective or the forest"
    (for ([entry (in-list `((,(squared) "objective" "multi:softmax")
                            (,(fit "count:poisson" #:data counts) "objective" "binary:logistic")
                            (,(quantiles) "quantile_alpha" "[0.5,0.1,0.9]")
                            (,(fit "reg:tweedie" #:data sides) "tweedie_variance_power" "3")
                            (,(two-classes) "scale_pos_weight" "-1")
                            (,(fit "reg:squarederror" #:rounds 0) "num_parallel_tree" "0")))])
      (match-define (list model key value) entry)
      (with-check-info (['key key] ['value value])
        (check-error-keeps model error-of-set (setting-all (list (cons key value)))))))

  (test-case "a refused value of a parameter of the rounds to come is not used in them"
    (define (next-bytes model)
      (booster-update-one-iter! model 3 dm)
      (booster->model-bytes model))
    (define expected (next-bytes (squared)))
    (for* ([(key values) (in-hash (hash 'eta '("-1" "1e39" "1/2")
                                        'gamma '("-1" "low")
                                        'lambda '(-1)
                                        'subsample '(-0.5 1.5)
                                        'colsample_bytree '(1.5)
                                        'max_depth '(-1 1.5 "3.0" "nope")
                                        'max_leaves '("1e39")
                                        'seed '("nope")
                                        'verbosity '(4 "loud")))]
           [value (in-list values)])
      (define model (squared))
      (with-check-info (['key key] ['value value])
        (check-error-keeps model error-of-set (setting key value))
        (check-not-exn (lambda () (booster-set-param! model 'objective "reg:squarederror")))
        (check-equal? (booster-boosted-rounds (train dm #:from model #:rounds 1)) 4)
        (check-equal? (next-bytes model) expected))))

  (test-case "a trained model keeps its kind of booster, and its rounds"
    (define model (squared))
    (check-error-keeps model #rx"^booster-set-param!: the rounds .* another kind of booster"
                       (setting 'booster "gblinear"))
    (check-equal? (booster-boosted-rounds model) 3))

  (define (check-config-refused model config pattern)
    (check-error-keeps model (regexp (string-append "^booster-set-config!: " pattern))
                       (lambda (b) (booster-set-config! b config)))
    (check-error-keeps model (regexp (string-append "^booster-load-json-config!: " pattern))
                       (lambda (b) (foreign:booster-load-json-config! b config))))

  (test-case "a configuration of another objective is refused, and the objective can change later"
    (define model (squared))
    (for ([other (in-list (list two-classes three-classes expectiles))])
      (check-config-refused model (booster-config (other)) ".*another objective than the model"))
    (check-config-refused (three-classes) (booster-config (squared)) ".*another objective")
    (define changed (reread model))
    (booster-set-param! model 'objective "count:poisson")
    (booster-set-param! changed 'objective "count:poisson")
    (check-equal? (predict model X) (predict changed X))
    (check-not-equal? (predict model X) (predict (squared) X)))

  (test-case "a configuration of the same objective with other outputs, or that is damaged"
    (define four-classes
      (fit "multi:softprob" '(num_class . 4) #:data classes))
    (check-config-refused (three-classes) (booster-config four-classes)
                          ".*of the model: 3 classes\n.*of the parameters: 4 classes")
    (define config (booster-config (squared)))
    (check-config-refused (squared) (string-replace config "\"num_class\":\"0\"" "\"num_class\":\"3\"")
                          ".*of the parameters: 3 classes")
    (for ([damaged (in-list (list "" "nope" "[1]" "null" (substring config 0 200)
                                  (string-replace config "\"max_depth\":\"" "\"max_depth\":\"x")
                                  (string-replace config "\"generic_param\"" "\"parameters\"")))])
      (check-config-refused (squared) damaged "FFI call failed")))

  (define (warnings-of thunk)
    (define lines '())
    (call-with-log-callback (lambda (line) (set! lines (cons line lines))) thunk)
    (reverse lines))

  (define (call-with-verbosity verbosity thunk)
    (define before (xgboost-global-config))
    (dynamic-wind
      (lambda () (xgboost-set-global-config! (format "{\"verbosity\":~a}" verbosity)))
      thunk
      (lambda () (xgboost-set-global-config! before))))

  (test-case "XGBoost warns once of a change, and the verbosity is as before"
    (define linear #rx"reg:linear is now deprecated")
    (define (check-lines verbosity expected change!)
      (define lines
        (call-with-verbosity
         verbosity
         (lambda ()
           (define before (xgboost-global-config))
           (begin0 (warnings-of change!)
                   (check-equal? (xgboost-global-config) before)))))
      (check-equal? (length lines) (length expected))
      (for ([line (in-list lines)] [pattern (in-list expected)])
        (check-regexp-match pattern line)))
    (define (set-linear! model . params)
      (foreign:booster-set-params! model (cons '("objective" . "reg:linear") params)))
    (define model (squared))
    (define line (squared '(booster . "gblinear")))
    (check-lines 1 (list linear) (lambda () (set-linear! (reread model))))
    (check-lines 0 '() (lambda () (set-linear! (reread model))))
    (check-lines 1 (list linear)
                 (lambda ()
                   (check-exn #rx"nothing"
                              (lambda () (set-linear! model '("eval_metric" . "nothing"))))))
    (check-lines 1 '(#rx"gblinear` is deprecated")
                 (lambda () (booster-set-config! line (booster-config line))))
    ;; XGBoost gives this one once in a process.
    (check-lines 1 '(#rx"manually specified the `updater`")
                 (lambda () (booster-set-param! model 'updater "grow_quantile_histmaker"))))

  (test-case "a parameter for the verbosity holds for the rest of the change, and after it"
    (define (verbosity-after verbosity)
      (define model (squared))
      (call-with-verbosity
       1
       (lambda ()
         (define lines
           (warnings-of
            (lambda ()
              (foreign:booster-set-params! model `(("objective" . "reg:linear")
                                                   ("verbosity" . ,verbosity))))))
         (list (length lines) (xgboost-global-config)))))
    (check-match (verbosity-after "0") (list 0 (regexp #rx"\"verbosity\":0")))
    (check-match (verbosity-after "1") (list 1 (regexp #rx"\"verbosity\":1")))))
