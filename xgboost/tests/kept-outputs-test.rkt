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
  (define (quantiles) (fit "reg:quantileerror" '(quantile_alpha 0.1 0.5 0.9)))
  (define (squared) (fit "reg:squarederror"))
  (define (three-classes [rounds 3])
    (fit "multi:softprob" '(num_class . 3) #:data classes #:rounds rounds))
  (define (two-classes) (fit "binary:logistic" #:data sides))

  ;; Checks that `change!` is refused by `who` and leaves the model as it was.
  (define (check-kept who model outputs new-outputs change!)
    (define bytes (booster->model-bytes model))
    (define predictions (predict model X))
    (check-refused 'read who
                   (list "the parameters give another number of outputs than the model has"
                         (format "outputs of the model: ~a" outputs)
                         (format "outputs of the parameters: ~a" new-outputs))
                   (lambda () (change! model)))
    (check-equal? (predict model X) predictions)
    (check-equal? (booster->model-bytes model) bytes))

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
    (for ([entry (in-list `((,squared 1 2 num_class 2)
                            (,squared 1 2 num_target "2")
                            (,two-classes 1 3 num_class 3)
                            (,three-classes 3 2 num_class 2)
                            (,three-classes 3 4 num_class 4)
                            (,expectiles 3 2 num_target 2)))])
      (match-define (list make outputs new-outputs key value) entry)
      (with-check-info (['key key] ['value value])
        (check-kept 'booster-set-param! (make) outputs new-outputs (setting key value))))
    (check-kept 'train (two-classes) 1 3
                (continuing #:data sides '(objective . "multi:softprob") '(num_class . 3))))

  (test-case "a trained model takes no objective with other outputs"
    (for ([make (in-list (list squared expectiles three-classes))]
          [outputs (in-list '(1 3 3))])
      (check-kept 'booster-set-param! (make) outputs 2 (setting 'objective "reg:normal")))
    (check-kept 'train (expectiles) 3 2
                (continuing '(objective . "reg:quantileerror") '(quantile_alpha 0.1 0.9)))
    (check-kept 'train (squared) 1 3
                (continuing '(objective . "reg:expectileerror") '(expectile_alpha 0.1 0.5 0.9))))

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
                            (,(fit "reg:normal") objective "reg:squarederror")
                            (,(squared) num_class 1)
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
    (check-equal? (length (car (predict untrained classes))) 3)))
