#lang racket/base

;; Models that version 0.4 saved, with XGBoost 3.0.5, and one of Python's.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           (only-in racket/file file->bytes)
           (only-in racket/list append* append-map argmax count first second)
           (only-in racket/runtime-path define-runtime-path)
           rackunit
           (only-in threading ~>)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-load-model!
                               booster-load-model-from-bytes!
                               booster-unserialize-from-bytes!))
           "../main.rkt"
           "python-fixture.rkt"
           "refusal.rkt")

  ;; XGBoost warns of a snapshot from an older version.
  (xgboost-set-global-config! "{\"verbosity\": 0}")

  (define-runtime-path models "models")

  (define (model-file name)
    (build-path models name))

  (define table
    (dataset-table '("color" "zone" "size")
                   (list (map (lambda (color) (or color dataset-missing))
                              '("red" "green" "blue" "pink" #f "teal" "blue" "red"
                                "green" #f "grey" "blue" "teal" "pink" "grey" "red"))
                         '(30 10 20 10 30 20 30 10 20 10 20 30 10 30 20 20)
                         '(1.0 2.0 3.0 4.0 5.0 6.0 0.0 1.0 2.0 3.0 4.0 0.0 2.0 5.0 1.0 3.0))))

  (define labels '(9.0 1.0 5.0 2.0 7.5 2.5 6.5 8.0 3.0 1.5 6.0 5.5 0.5 9.5 4.0 7.0))

  (define categories
    '(("color" "blue" "green" "grey" "pink" "red" "teal") ("zone" 10 20 30)))

  (define predictions-of-0.4
    (call-with-input-file* (model-file "predictions-0.4.rktd") read))

  (define regression-predictions (fixture-ref predictions-of-0.4 'regression))

  (define regressions
    (hash "a model" (load-model (model-file "regression-0.4.json"))
          "a snapshot" (bytes->booster (file->bytes (model-file "regression-0.4.bytes")))))

  (test-case "a categorical model keeps its categories and predictions"
    (for ([(what model) (in-hash regressions)])
      (with-check-info (['loaded what])
        (check-equal? (booster-categories model) categories)
        (check-equal? (booster-feature-names model) '("color" "zone" "size"))
        (for ([predict-with (in-list (list predict inplace-predict))])
          (check-false (python-difference "0.4" regression-predictions
                                          (predict-with model table)))))))

  (test-case "training goes on from it, and what it saves is read again"
    (for ([(what model) (in-hash regressions)])
      (define longer
        (train table #:labels labels #:categorical '("color" "zone") #:from model
               #:rounds 2 #:verbosity 0))
      (define again (model-bytes->booster (booster->model-bytes longer)))
      (with-check-info (['loaded what])
        (check-equal? (booster-boosted-rounds longer) 6)
        (check-equal? (booster-categories again) categories)
        (check-equal? (predict again table) (predict longer table))
        (check-false (python-difference "0.4" regression-predictions
                                        (predict longer table #:iteration-range '(0 . 4)))))))

  (test-case "a classifier has its classes and probabilities"
    (define classifier
      (booster->xgb-classifier-result (load-model (model-file "classifier-0.4.json"))))
    (define names '("high" "low" "mid"))
    (check-equal? (xgb-classifier-result-classes classifier) names)
    (define probabilities (fixture-ref predictions-of-0.4 'classifier))
    (check-false (python-difference "0.4" (append* probabilities)
                                    (append* (xgb-classifier-predict-proba classifier table))))
    (check-equal? (xgb-classifier-predict classifier table)
                  (for/list ([row (in-list probabilities)])
                    (cdr (argmax car (map cons row names))))))

  (test-case "a quantile model has the same margins, and its values are in order"
    (define model (load-model (model-file "quantile-0.4.json")))
    (define rows
      (for/list ([i (in-range 16)])
        (list (modulo (* i 7) 16) (modulo (* i i) 5))))
    (define quantiles (fixture-ref predictions-of-0.4 'quantile))
    (define (crossing? row)
      (not (apply <= row)))
    (check-equal? (count crossing? quantiles) 5)
    (for ([predict-with (in-list (list predict inplace-predict))])
      (check-false (python-difference "0.4" (append* quantiles)
                                      (append* (predict-with model rows #:output 'margin))))
      (check-false (python-difference "sorted"
                                      (append-map (lambda (row) (sort row <)) quantiles)
                                      (append* (predict-with model rows))))))

  (test-case "a model with splits at the edges of 3.0.5 does not take the bins of its own rows"
    (define rows
      (for/list ([i (in-range 100)])
        (list (/ (modulo (* i 7919) 1009) 8.0)
              (- (/ (modulo (* i i 31) 997) 4.0) 60.5))))
    (define ys (for/list ([row (in-list rows)]) (+ (first row) (* 0.5 (second row)))))
    (define bins (quantile-dmatrix rows #:labels ys #:max-bin 8))
    (define old (load-model (model-file "bins-0.4.json")))
    (refused read predict
             ["a split of the model is inside a bin" "that trained the model, if there is one"]
             (predict old bins))
    (refused read booster-eval-one-iter ["a split of the model is inside a bin"]
             (booster-eval-one-iter old 0 `(("mine" . ,bins))))
    (define predictions (fixture-ref predictions-of-0.4 'bins))
    (for ([data (in-list (list rows (dmatrix rows)))])
      (check-false (python-difference "0.4" predictions (predict old data))))
    (define new
      (train (dmatrix rows #:labels ys)
             #:rounds 3
             #:params '((max_bin . 8) (max_depth . 2) (verbosity . 0))))
    (check-equal? (predict new bins) (predict new rows)))

  (test-case "a model with multi-output trees is refused by each way to read it"
    (define refusal #rx"multi-output trees of an older XGBoost.*train it again")
    (define json (model-file "multi-output-0.4.json"))
    (define ubj (model-file "multi-output-0.4.ubj"))
    (define snapshot (file->bytes (model-file "multi-output-0.4.bytes")))
    (define (go-on from)
      (train '((1.0 2.0)) #:labels '(1) #:from from #:verbosity 0))
    (for ([read-model
           (in-list
            (list (lambda () (bytes->booster snapshot))
                  (lambda () (foreign:booster-unserialize-from-bytes! (booster) snapshot))))])
      (check-exn refusal read-model))
    (for* ([file (in-list (list json ubj))]
           [read-model
            (in-list
             (list (lambda () (load-model file))
                   (lambda () (model-bytes->booster (file->bytes file)))
                   (lambda () (foreign:booster-load-model! (booster) file))
                   (lambda () (foreign:booster-load-model-from-bytes! (booster) (file->bytes file)))
                   (lambda () (go-on file))
                   (lambda () (go-on (file->bytes file)))))])
      (check-exn refusal read-model))
    (define through-missing (build-path models "missing" 'up "multi-output-0.4.json"))
    (for ([read-model (in-list (list load-model go-on))])
      (check-exn refusal (lambda () (read-model through-missing)))))

  (test-case "a booster that refused a model is as it was"
    (define data (dmatrix '((1.0) (2.0) (3.0)) #:labels '(1 2 4)))
    (define b (train data #:rounds 2 #:verbosity 0))
    (define before (predict b data))
    (check-exn exn:fail:contract?
               (lambda () (foreign:booster-load-model! b (model-file "multi-output-0.4.ubj"))))
    (check-equal? (predict b data) before))

  ;; From 3.1 on, Python saves the categories of pandas in the model, which are not read.
  (test-case "a categorical model of Python predicts from codes, and training cannot go on from it"
    (define fixture (read-fixture "other/categorical-model"))
    (define rows (fixture-ref fixture 'rows))
    (define model (~> fixture (fixture-value 'model) string->bytes/utf-8 model-bytes->booster))
    (check-equal? (booster-feature-types model) '("c" "float"))
    (check-equal? (booster-categories model) '())
    (for ([b (in-list (list model (model-bytes->booster (booster->model-bytes model))))]
          [predict-with (in-list (list predict inplace-predict))])
      (check-false (python-difference "codes" (fixture-ref fixture 'predictions)
                                      (predict-with b rows))))
    (check-exn #rx"^predict: X has a column that is not of codes"
               (lambda ()
                 (predict model (dataset-table '("color" "size") '(("red" "blue") (1.0 2.0))))))
    (define codes
      (dmatrix rows
               #:labels (fixture-ref fixture 'labels)
               #:feature-names '("color" "size")
               #:feature-types '("c" "float")))
    (check-exn #rx"^train: .*different categorical features"
               (lambda () (train codes #:from model #:rounds 1 #:verbosity 0)))))
