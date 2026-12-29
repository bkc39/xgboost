#lang racket/base

;; The contract of `booster-slice`, in both APIs.

(require (only-in racket/contract/base ->i rename-contract)
         "../structs.rkt"
         (only-in "core.rkt" booster-boosted-rounds))

(provide booster-slice/c)

;; -> #t or a sentence.  XGBoost has no message for some of these.
(define (slice-agrees b begin-layer end-layer)
  (define rounds (booster-boosted-rounds b #:who 'booster-slice))
  (define end (if (zero? end-layer) rounds end-layer))
  (cond
    [(not (< -1 begin-layer rounds))
     (format "begin-layer is ~a, but the model has ~a rounds" begin-layer rounds)]
    [(> end rounds) (format "end-layer is ~a, but the model has ~a rounds" end rounds)]
    [(<= end begin-layer)
     (format "the range from begin-layer ~a to end-layer ~a has no rounds" begin-layer end-layer)]
    [else #t]))

(define booster-slice/c
  (rename-contract
   (->i ([booster booster?] [begin-layer exact-integer?] [end-layer exact-integer?])
        ([step exact-positive-integer?])
        #:pre/desc (booster begin-layer end-layer)
        (slice-agrees booster begin-layer end-layer)
        [result booster?])
   'booster-slice))
