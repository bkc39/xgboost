#lang racket/base

;; The contracts of what takes a trained model: a booster, or the result of a fit.

(require (only-in racket/contract/base and/c)
         (only-in "../foreign/structs.rkt" booster?)
         (only-in "booster.rkt" gblinear?)
         (only-in "estimator.rkt" estimator-result-booster estimator-result?)
         (only-in "input-contracts.rkt" explained)
         (only-in "prediction-contracts.rkt" fitted-problem))

(provide model->booster
         tree-model/c)

(define (model->booster model)
  (if (estimator-result? model) (estimator-result-booster model) model))

(define (model/c who)
  (define (model-problem model)
    (define b (model->booster model))
    (if (booster? b) (fitted-problem who b) "expected a booster, or the result of a fit"))
  (explained 'model/c model-problem))

(define (tree-model/c who)
  (define (trees-problem model)
    (and (gblinear? (model->booster model) #:who who) "the model is linear and has no trees"))
  (and/c (model/c who) (explained 'tree-model/c trees-problem)))
