#lang racket/base

(module+ test
  (require datasets/core
           racket/runtime-path
           rackunit
           "../../main.rkt")

  (define-runtime-module-path-index program "../24-cuda-regression.rkt")

  ;; Each prediction needs its own DMatrix: XGBoost keeps the predictions of those it has seen.
  (define (patients)
    (dmatrix (load-dataset-table 'diabetes) #:labels "response"))

  (when (cuda-available?)
    (check >= (dynamic-require program 'accuracy) 9/10)
    (define model (train (patients) #:rounds 20 #:params '((device . "cuda"))))
    (check-regexp-match #rx"\"device\":\"cuda" (booster-config model))
    (define on-gpu (predict model (patients)))
    (booster-set-param! model 'device "cpu")
    (check-regexp-match #rx"\"device\":\"cpu" (booster-config model))
    (for ([a (in-list on-gpu)] [b (in-list (predict model (patients)))])
      (check-= a b 1e-2))))
