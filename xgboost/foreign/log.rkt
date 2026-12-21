#lang racket/base

;; XGBoost log lines are queued in the shim while a native call runs and
;; handed to the registered Racket sink only after that call has returned, so
;; no Racket code runs inside XGBoost.

(require "raw/global.rkt")

(provide deliver-log-lines!
         set-log-sink!)

(define current-sink #f)

(define (set-log-sink! proc)
  (set! current-sink proc))

(define (drain-log-lines)
  (let loop ([capacity 0] [buf #""])
    (define-values (rc len count) (xgb-log-drain/raw capacity buf))
    (case rc
      [(0)
       (for/list ([line (in-list (regexp-split #rx#"\0" buf 0 len))]
                  [_ (in-range count)])
         (bytes->string/utf-8 line #\uFFFD))]
      [(2) (loop len (make-bytes len))]
      [else '()])))

(define (deliver-log-lines!)
  (define sink current-sink)
  (when sink
    (for-each sink (drain-log-lines))))
