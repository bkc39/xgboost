#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           "../../main.rkt"
           "../35-regressor.rkt")

  (check-equal? (booster-boosted-rounds model) (+ (booster-best-iteration model) 1 20))
  (check < model-rmse 75)
  (check < model-rmse (- mean-rmse 8))
  (match-define (list* (cons first-name first-share) (cons _ second-share) _) importances)
  (check-equal? first-name "ltg")
  (check > first-share (* 3/2 second-share)))
