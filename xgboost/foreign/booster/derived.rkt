#lang racket/base

;; What the caller has derived from a model's attributes and feature info, or from its
;; configuration, kept with its booster for as long as they cannot have changed.  Every
;; native call that may change the first is in `change-info!`, and the second in
;; `change-config!`, but for a learning rate and a round.  A round changes nothing of
;; the objective, metrics and outputs, unless it is the first.

(require (only-in ffi/unsafe/atomic call-as-uninterruptible)
         (only-in "../structs.rkt"
                  booster-impl-config-derived
                  booster-impl-derived
                  set-booster-impl-config-derived!
                  set-booster-impl-derived!))

(provide booster-config-derived
         booster-derived
         change-config!
         change-info!)

;; `derive` runs after its box is taken, so a change while it runs leaves its result
;; in a box that no later call looks into.
(define (derive-once kept derive keep?)
  (cond
    [(unbox kept)]
    [else
     (define lasts? (keep?))
     (define derived (derive))
     (when lasts?
       (set-box! kept derived))
     derived]))

(define (booster-derived b derive)
  (derive-once (booster-impl-derived b) derive (lambda () #t)))

;; `rounds?` tells whether the booster has any.
(define (booster-config-derived b derive #:rounds? [rounds? (lambda () #t)])
  (derive-once (booster-impl-config-derived b) derive rounds?))

;; These return the status of `raw`.  A call that failed may have changed something.
(define (change-info! b raw)
  (change! b raw set-booster-impl-derived!))

(define (change-config! b raw)
  (change! b raw set-booster-impl-config-derived!))

(define (change! b raw set-kept!)
  (define (change)
    (begin0 (raw)
            (set-kept! b (box #f))))
  (call-as-uninterruptible change))

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../structs.rkt" wrap-booster))

  (define (unexpected)
    (error "derived again"))

  (define kinds
    (list (list booster-derived change-info!) (list booster-config-derived change-config!)))

  (test-case "derived once, until a change"
    (for ([kind (in-list kinds)])
      (match-define (list derived change!) kind)
      (define b (wrap-booster #f '()))
      (check-equal? (derived b (lambda () 1)) 1)
      (check-equal? (derived b unexpected) 1)
      (check-equal? (change! b (lambda () 7)) 7)
      (check-equal? (derived b (lambda () 2)) 2)
      (check-equal? (derived b unexpected) 2)))

  (test-case "a change of one kind keeps what is of the other"
    (define b (wrap-booster #f '()))
    (check-equal? (booster-derived b (lambda () 1)) 1)
    (change-config! b void)
    (check-equal? (booster-derived b unexpected) 1)
    (check-equal? (booster-config-derived b (lambda () 2)) 2)
    (change-info! b void)
    (check-equal? (booster-config-derived b unexpected) 2))

  (test-case "what a change overtook is not kept"
    (for ([kind (in-list kinds)])
      (match-define (list derived change!) kind)
      (define b (wrap-booster #f '()))
      (define (derive-slowly)
        (thread-wait (thread (lambda () (change! b void))))
        'old)
      (check-equal? (derived b derive-slowly) 'old)
      (check-equal? (derived b (lambda () 'new)) 'new)))

  (test-case "nothing of the configuration is kept before the first round"
    (define b (wrap-booster #f '()))
    (define trained? #f)
    (define (derived derive)
      (booster-config-derived b derive #:rounds? (lambda () trained?)))
    (define (train-meanwhile)
      (set! trained? #t)
      1)
    (check-equal? (derived train-meanwhile) 1)
    (check-equal? (derived (lambda () 2)) 2)
    (check-equal? (derived unexpected) 2))

  (test-case "an error is not kept"
    (define b (wrap-booster #f '()))
    (check-exn #rx"derived again" (lambda () (booster-derived b unexpected)))
    (check-equal? (booster-derived b (lambda () 3)) 3)))
