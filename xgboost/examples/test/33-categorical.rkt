#lang racket/base

(module+ test
  (require datasets/core
           rackunit
           "../../main.rkt"
           "../33-categorical.rkt")

  (for ([women (in-list (by-class "Female"))] [men (in-list (by-class "Male"))])
    (check > women (+ men 1/10)))
  (check-exn #rx"Crew" (lambda () (xgb-classifier-predict-proba fit crew)))
  (check-equal? (length crew-chances) (dataset-table-row-count crew)))
