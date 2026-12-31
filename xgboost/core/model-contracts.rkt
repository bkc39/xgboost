#lang racket/base

;; The contracts of what takes a trained model: a booster, or the result of a fit.

(require (only-in racket/contract/base and/c or/c)
         (only-in racket/format ~a)
         (only-in "../foreign/structs.rkt" booster?)
         (only-in "booster.rkt" booster-outputs gblinear?)
         (only-in "estimator.rkt" estimator-result-booster estimator-result?)
         (only-in "input-contracts.rkt" explained)
         (only-in "prediction-contracts.rkt" fitted-problem))

(provide importance-type/c
         model->booster
         scored-model/c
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

;; A model with one score for each feature.
(define (scored-model/c who)
  (define (scores-problem model)
    (define b (model->booster model))
    (define outputs (if (gblinear? b #:who who) (booster-outputs b #:who who) 1))
    (and (> outputs 1)
         (~a "the model is linear and has " outputs " coefficients for each feature")))
  (and/c (model/c who) (explained 'scored-model/c scores-problem)))

(define (importance-type/c who model)
  (define (type-problem importance-type)
    (and (not (equal? importance-type "weight"))
         (gblinear? (model->booster model) #:who who)
         "the model is linear and has only \"weight\", its coefficients"))
  (and/c (or/c "weight" "gain" "cover" "total_gain" "total_cover")
         (explained 'importance-type/c type-problem)))
