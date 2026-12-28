#lang racket/base

(require (only-in "../foreign.rkt" xgboost-register-log-callback!))

(provide call-with-log-callback)

(define (call-with-log-callback callback thunk)
  (dynamic-wind
    (lambda () (xgboost-register-log-callback! callback))
    thunk
    (lambda () (xgboost-register-log-callback! #f))))
