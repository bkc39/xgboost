#lang racket/base

;; The functions that predict from rows, by name. Each takes a booster and the
;; keywords of a prediction.

(require "../main.rkt"
         "input-kinds.rkt"
         (only-in "trained-boosters.rkt" on-data))

(provide in-place-predictors
         predictors)

(define (in-place-predictors rows)
  (define-values (indptr indices entries) (rows->csr rows))
  (hash 'inplace-predict (on-data inplace-predict rows)
        'inplace-predict-csr
        (on-data inplace-predict-csr indptr indices entries (length (car rows)))
        'inplace-predict-columns (on-data inplace-predict-columns (rows->columns rows))))

(define (predictors rows)
  (hash-set (in-place-predictors rows) 'predict (on-data predict rows)))
