#lang racket/base

;; The contracts of what takes a trained model: a booster, or the result of a fit.

(require (only-in racket/contract/base and/c or/c)
         (only-in racket/format ~a ~s)
         (only-in racket/string string-join)
         (only-in "../foreign/structs.rkt" booster?)
         (only-in "booster.rkt" booster-outputs booster-tree-count gblinear?)
         (only-in "estimator.rkt" estimator-result-booster estimator-result?)
         (only-in "evaluation.rkt" booster-eval-history history-metrics)
         (only-in "input-contracts.rkt" explained)
         (only-in "prediction-contracts.rkt" fitted-problem)
         (only-in "training-contracts.rkt" eval-history/c))

(provide ->history
         drawn-model/c
         history/c
         importance-type/c
         metric/c
         model->booster
         scored-model/c
         tree-index/c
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

;; A model with a tree to draw.
(define (drawn-model/c who)
  (define (no-trees-problem model)
    (and (zero? (booster-tree-count (model->booster model) #:who who)) "the model has no trees"))
  (and/c (tree-model/c who) (explained 'drawn-model/c no-trees-problem)))

(define (tree-index/c who model)
  (define trees (booster-tree-count (model->booster model) #:who who))
  (define (index-problem index)
    (and (>= index trees)
         (~a "the model has " trees (if (= trees 1) " tree" " trees") ", counted from 0")))
  (and/c exact-nonnegative-integer? (explained 'tree-index/c index-problem)))

;; A model has a history if it was trained with evaluation sets here.
(define history/c
  (explained 'history/c
             (lambda (v)
               (define history (->history v))
               (cond
                 [(not history)
                  "expected a booster, the result of a fit, or an evaluation history"]
                 [(pair? (history-metrics history)) #f]
                 [(estimator-result? v)
                  "the model has no evaluation history; fit it with #:eval-set"]
                 [(booster? v) "the model has no evaluation history; train it with #:evals"]
                 [else "the evaluation history has no scores"]))))

;; -> the history of a model, or the history itself; #f for others.
(define (->history v)
  (define b (model->booster v))
  (cond
    [(booster? b) (booster-eval-history b)]
    [(eval-history/c v) v]
    [else #f]))

;; One metric of the history, or #f.
(define (metric/c history)
  (define metrics (history-metrics (->history history)))
  (explained 'metric/c
             (lambda (metric)
               (and metric
                    (not (member metric metrics))
                    (~a "the metrics are " (string-join (map ~s metrics) ", "))))))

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
