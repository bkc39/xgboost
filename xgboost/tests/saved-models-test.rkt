#lang racket/base

;; Models that version 0.4 saved, with XGBoost 3.0.5, and one of Python's.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           (only-in racket/file file->bytes)
           (only-in racket/list append*)
           (only-in racket/match match-lambda)
           (only-in racket/runtime-path define-runtime-path)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "python-fixture.rkt")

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
    '(8.04097843170166 1.8738675117492676 5.033140659332275 2.75243878364563
      6.860702991485596 3.1402156352996826 5.616640567779541 6.8756842613220215
      3.3952157497406006 2.75243878364563 5.033140659332275 5.616640567779541
      1.6188673973083496 8.284953117370605 5.033140659332275 6.571934223175049))

  (define probabilities-of-0.4
    '((0.6089798808097839 0.1959153264760971 0.19510482251644135)
      (0.2007346749305725 0.6118748784065247 0.18739046156406403)
      (0.23462803661823273 0.21886463463306427 0.5465072989463806)
      (0.23458456993103027 0.5859612226486206 0.1794542372226715)
      (0.5688804984092712 0.21535833179950714 0.21576116979122162)
      (0.2007346749305725 0.6118748784065247 0.18739046156406403)
      (0.38417842984199524 0.17609941959381104 0.43972212076187134)
      (0.5436704158782959 0.22807824611663818 0.22825130820274353)
      (0.2007346749305725 0.6118748784065247 0.18739046156406403)
      (0.23458456993103027 0.5859612226486206 0.1794542372226715)
      (0.4657406806945801 0.26712965965270996 0.26712965965270996)
      (0.38417842984199524 0.17609941959381104 0.43972212076187134)
      (0.2007346749305725 0.6118748784065247 0.18739046156406403)
      (0.5688804984092712 0.21535833179950714 0.21576116979122162)
      (0.3278762996196747 0.1921994835138321 0.47992417216300964)
      (0.6083962917327881 0.19572758674621582 0.1958760917186737)))

  (define regressions
    (hash "a model" (load-model (model-file "regression-0.4.json"))
          "a snapshot" (bytes->booster (file->bytes (model-file "regression-0.4.bytes")))))

  (test-case "a categorical model keeps its categories and predictions"
    (for ([(what model) (in-hash regressions)])
      (with-check-info (['loaded what])
        (check-equal? (booster-categories model) categories)
        (check-equal? (booster-feature-names model) '("color" "zone" "size"))
        (for ([predict-with (in-list (list predict inplace-predict))])
          (check-false (python-difference "0.4" predictions-of-0.4 (predict-with model table)))))))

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
        (check-false (python-difference "0.4" predictions-of-0.4
                                        (predict longer table #:iteration-range '(0 . 4)))))))

  (test-case "a classifier has its classes and probabilities"
    (define classifier
      (booster->xgb-classifier-result (load-model (model-file "classifier-0.4.json"))))
    (define names '("high" "low" "mid"))
    (check-equal? (xgb-classifier-result-classes classifier) names)
    (check-false (python-difference "0.4" (append* probabilities-of-0.4)
                                    (append* (xgb-classifier-predict-proba classifier table))))
    (check-equal? (xgb-classifier-predict classifier table)
                  (map (match-lambda
                         [(list high low mid)
                          (define highest (max high low mid))
                          (cond [(= high highest) "high"] [(= low highest) "low"] [else "mid"])])
                       probabilities-of-0.4)))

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
