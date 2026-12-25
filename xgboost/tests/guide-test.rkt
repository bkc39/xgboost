#lang racket/base

;; What the chapters of the guide say of their examples.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           rackunit
           "chapter.rkt")

  (test-case "Getting Started"
    (call-with-chapter
     "getting-started"
     (lambda (ev)
       (check >= (ev '(accuracy fit)) 9/10)
       (check-equal? (ev '(xgb-classifier-predict-proba loaded test))
                     (ev '(xgb-classifier-predict-proba fit test)))
       (check-equal? (ev '(xgb-classifier-result-classes loaded)) '("B" "M"))
       (check < (ev '(booster-boosted-rounds (xgb-classifier-result-booster fit))) 500))))

  (test-case "Estimators, train and cv"
    (call-with-chapter
     "choosing"
     (lambda (ev)
       (check-equal? (ev '(dataset-table-row-count patients)) 442)
       (check-equal? (ev '(length (booster-feature-names model))) 10)
       (check-equal? (ev '(booster-boosted-rounds longer)) 60)
       (check-exn exn:fail:contract? (lambda () (ev '(predict model patients))))
       (check-exn #rx"this is for a fit"
                  (lambda () (ev '(cv patients #:labels "response" #:params params)))))))

  (test-case "Data"
    (call-with-chapter
     "data"
     (lambda (ev)
       (check-equal? (ev '(dataset-table-row-count air)) 153)
       (check-equal? (ev '(count (lambda (row) (nan? (first row))) sun)) 7)
       (check-equal? (ev '(dmatrix-rows dtrain)) (- 153 37))
       (check-equal? (ev '(dmatrix-label (uri->dmatrix "ozone.dmatrix")))
                     (ev '(dmatrix-label dtrain)))
       (check-equal? (ev '(map dmatrix-rows (list dtest dfit))) '(29 87)))))

  (test-case "Training"
    (call-with-chapter
     "training"
     (lambda (ev)
       (check-equal? (ev '(+ 21 (booster-best-iteration stopped)))
                     (ev '(booster-boosted-rounds stopped)))
       (check < (ev '(booster-boosted-rounds early)) 1000)
       (check-equal? (ev '(booster-boosted-rounds final))
                     (ev '(length (cdr (first (cv-result-scores scores))))))
       (check-equal? (ev '(map booster-boosted-rounds (list model longer))) '(50 75)))))

  (test-case "Prediction"
    (call-with-chapter
     "prediction"
     (lambda (ev)
       (check-equal? (ev '(predictions-shape all)) '(178 3))
       (for ([halves (in-list (ev '(predict second-half X)))]
             [whole (in-list (ev '(predict alcohol wine
                                           #:columns (booster-feature-names alcohol))))])
         (check-= halves whole 1e-5)))))

  (test-case "Models"
    (call-with-chapter
     "models"
     (lambda (ev)
       (check-equal? (ev '(booster-attr (model-bytes->booster (booster->model-bytes model))
                                        "trained-on"))
                     "diabetes")
       (check-equal? (ev '(length (xgb-regressor-result-feature-importances fit))) 10))))

  (test-case "Process Settings and the GPU"
    (call-with-chapter
     "config"
     (lambda (ev)
       (check-regexp-match #rx"max_dept.*not used" (ev '(car messages)))
       (check-equal? (ev '(length messages)) 1)
       (check-equal? (ev '(xgboost-global-config)) (ev 'saved))))))
