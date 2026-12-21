#lang racket/base

;; XGBoost log lines are queued in the shim while a native call runs and
;; handed to the registered Racket sink only after that call has returned, so
;; no Racket code runs inside XGBoost.

(require (only-in racket/list append-map)
         "raw/global.rkt")

(provide deliver-log-lines!
         set-log-sink!
         xgb-ok
         xgb-buffer-too-small)

(define xgb-ok 0)
(define xgb-buffer-too-small 2)

(define current-sink #f)

(define (set-log-sink! proc)
  (set! current-sink proc))

(define (not-break? v)
  (not (exn:break? v)))

(define (queued-lines buf len count)
  (if (zero? count)
      '()
      (map (lambda (line) (bytes->string/utf-8 line #\uFFFD))
           (regexp-split #rx#"\0" buf 0 (sub1 len)))))

(define (drain-log-lines [drain xgb-log-drain/raw])
  (let loop ([capacity 0] [buf #""])
    (define-values (rc len count) (drain capacity buf))
    (cond
      [(= rc xgb-ok) (queued-lines buf len count)]
      [(= rc xgb-buffer-too-small) (loop len (make-bytes len))]
      [else
       (error 'xgboost-log "draining queued log lines failed (rc=~a): ~a"
              rc (xgb-last-error/raw))])))

(define (call-sink sink line)
  (with-handlers ([not-break? list])
    (sink line)
    '()))

(define (deliver-lines sink lines)
  (append-map (lambda (line) (call-sink sink line)) lines))

;; Delivers every queued line and returns the values raised along the way,
;; oldest first, instead of raising them.
(define (deliver-log-lines! [drain xgb-log-drain/raw])
  (define sink current-sink)
  (with-handlers ([not-break? list])
    (if sink (deliver-lines sink (drain-log-lines drain)) '())))

(module+ test
  (require rackunit)

  (define (fake-drain lines)
    (define payload
      (apply bytes-append (map (lambda (s) (bytes-append s #"\0")) lines)))
    (lambda (capacity buf)
      (cond
        [(< capacity (bytes-length payload))
         (values xgb-buffer-too-small (bytes-length payload) (length lines))]
        [else
         (bytes-copy! buf 0 payload)
         (values xgb-ok (bytes-length payload) (length lines))])))

  (define (with-sink sink thunk)
    (define saved current-sink)
    (dynamic-wind (lambda () (set-log-sink! sink))
                  thunk
                  (lambda () (set-log-sink! saved))))

  (test-case "every line reaches the sink even when it raises, first raise first"
    (define seen '())
    (define raised
      (with-sink (lambda (line)
                   (set! seen (cons line seen))
                   (unless (equal? line "c") (raise line)))
        (lambda () (deliver-log-lines! (fake-drain '(#"a" #"" #"c"))))))
    (check-equal? (reverse seen) '("a" "" "c"))
    (check-equal? raised '("a" "")))

  (test-case "a failed drain is returned, not dropped"
    (define raised
      (with-sink void
        (lambda () (deliver-log-lines! (lambda (_capacity _buf) (values 1 0 0))))))
    (check-match raised (list (? exn:fail? (app exn-message (regexp #rx"rc=1")))))))
