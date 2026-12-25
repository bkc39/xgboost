#lang racket/base

;; What the caller has derived from a model's attributes and feature info, kept with
;; its booster for as long as they cannot have changed.  Every native call that may
;; change them is in `change-info!`.

(require (only-in ffi/unsafe/atomic call-as-uninterruptible)
         (only-in "../structs.rkt" booster-impl-derived set-booster-impl-derived!))

(provide booster-derived
         change-info!)

;; `derive` runs after its box is taken, so a change while it runs leaves its result
;; in a box that no later call looks into.
(define (booster-derived b derive)
  (define kept (booster-impl-derived b))
  (or (unbox kept)
      (let ([derived (derive)])
        (set-box! kept derived)
        derived)))

;; Returns the status of `raw`.  A call that failed may have changed something.
(define (change-info! b raw)
  (define (change)
    (begin0 (raw)
            (set-booster-impl-derived! b (box #f))))
  (call-as-uninterruptible change))

(module+ test
  (require rackunit
           (only-in "../structs.rkt" wrap-booster))

  (define (unexpected)
    (error "derived again"))

  (test-case "derived once, until a change"
    (define b (wrap-booster #f '()))
    (check-equal? (booster-derived b (lambda () 1)) 1)
    (check-equal? (booster-derived b unexpected) 1)
    (check-equal? (change-info! b (lambda () 7)) 7)
    (check-equal? (booster-derived b (lambda () 2)) 2)
    (check-equal? (booster-derived b unexpected) 2))

  (test-case "what a change overtook is not kept"
    (define b (wrap-booster #f '()))
    (define (derive-slowly)
      (thread-wait (thread (lambda () (change-info! b void))))
      'old)
    (check-equal? (booster-derived b derive-slowly) 'old)
    (check-equal? (booster-derived b (lambda () 'new)) 'new))

  (test-case "an error is not kept"
    (define b (wrap-booster #f '()))
    (check-exn #rx"derived again" (lambda () (booster-derived b unexpected)))
    (check-equal? (booster-derived b (lambda () 3)) 3)))
