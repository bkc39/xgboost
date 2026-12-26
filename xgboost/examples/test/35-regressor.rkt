#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           "../35-regressor.rkt")

  (check < error 75)
  (check < error (- error-of-mean 8))
  (match-define (list* (cons first-name first-share) (cons _ second-share) _) importances)
  (check-equal? first-name "ltg")
  (check > first-share (* 3/2 second-share)))
