#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           "../../main.rkt"
           "../33-categorical.rkt")

  (for ([women (in-list (by-class "Female"))] [men (in-list (by-class "Male"))])
    (check > women (+ men 1/10)))
  (check-exn #rx"Crew" (lambda () (xgb-classifier-predict-proba fit crew)))
  (match-define (list crew-women crew-men) crew-chances)
  (check-= crew-men 0.16 0.08)
  (check > crew-women (+ crew-men 1/10)))
