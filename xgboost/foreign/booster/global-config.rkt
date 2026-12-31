#lang racket/base

;; Calls that leave the global configuration of XGBoost as it was.

(require (only-in ffi/unsafe/atomic call-as-uninterruptible)
         "../raw/global.rkt")

(provide keep-globals
         quietly)

;; The global configuration is of the OS thread, so other Racket threads share it.
(define (global-config)
  (define-values (_status size) (xgb-get-global-config/raw 0 #""))
  (define config (make-bytes size))
  (xgb-get-global-config/raw size config)
  (bytes->string/utf-8 config))

;; What `raw` returns, and the global configuration that it leaves if that is another one.
(define (keep-globals raw)
  (define before (global-config))
  (define after #f)
  (define (run)
    (begin0 (raw)
            (set! after (global-config))))
  (define (keep)
    (dynamic-wind void run (lambda () (xgb-set-global-config/raw before))))
  (define result (call-as-uninterruptible keep))
  (values result (and (not (equal? before after)) after)))

(define (quietly raw)
  (define (raw/quiet)
    (xgb-set-global-config/raw "{\"verbosity\":0}")
    (raw))
  (define-values (result _globals) (keep-globals raw/quiet))
  result)
