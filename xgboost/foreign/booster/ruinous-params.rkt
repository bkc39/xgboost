#lang racket/base

;; Parameters that XGBoost takes together, and with which every prediction is NaN, or 0.

(require (only-in json string->jsexpr)
         (only-in racket/match match))

(provide needs-margins?
         ruinous-params)

(define no-logarithm
  (string-append "the objective \"survival:aft\" takes the logarithm of base_score, which must be "
                 "above 0"))

(define no-weights
  "the booster gblinear cannot learn with an infinite lambda; give a finite one")

;; What an error says of the parameters, and their names and values, or #f.
(define (ruinous-params learner)
  (match learner
    [(hash* ['objective (hash* ['name "survival:aft"])]
            ['learner_model_param (hash* ['base_score (app string->jsexpr scores)])])
     #:when (not (andmap positive? scores))
     (list no-logarithm "base_score" (if (= (length scores) 1) (car scores) scores))]
    [(hash* ['gradient_booster
             (hash* ['updater (hash* ['linear_train_param (hash* ['reg_lambda "inf"])])])])
     (list no-weights "lambda" +inf.0)]
    [_ #f]))

;; A base margin takes the place of base_score.
(define (needs-margins? ruinous)
  (eq? (car ruinous) no-logarithm))
