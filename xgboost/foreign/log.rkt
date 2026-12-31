#lang racket/base

;; XGBoost log lines are queued in the shim while a native call runs and
;; handed to the registered Racket sink only after that call has returned, so
;; no Racket code runs inside XGBoost.

(require (only-in racket/list append-map)
         (only-in racket/match == match)
         "raw/global.rkt")

(provide capture-log-lines!
         deliver-log-lines!
         set-log-sink!
         xgb-ok
         xgb-buffer-too-small)

(define xgb-ok 0)
(define xgb-buffer-too-small 2)

(define current-sink #f)

(define (set-log-sink! proc)
  (set! current-sink proc))

;; A parallel thread makes its calls in an OS thread of its own, which has its own
;; queue.
(define (capture-log-lines!)
  (when current-sink
    (xgb-log-capture-thread/raw)))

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

;; A sink's own XGBoost calls drain into the delivering call's queue
;; (`collecting`) so lines reach the sink in the order they were logged; the
;; lines those calls queue while their own lines are being delivered are
;; dropped (`'drop`), which ends a sink that logs on every line.  A thread the
;; sink starts inherits the parameter but is no part of the delivery, so the
;; value names the delivering thread.
(define current-nested-lines (make-parameter #f))

(define (nested-lines)
  (match (current-nested-lines)
    [(cons (== (current-thread)) nested) nested]
    [_ #f]))

(define (deliver-lines sink lines nested)
  (parameterize ([current-nested-lines (cons (current-thread) nested)])
    (append-map (lambda (line) (call-sink sink line)) lines)))

(define (deliver-batches sink lines)
  (define collecting (box '()))
  (define raised (deliver-lines sink lines collecting))
  (append raised (deliver-lines sink (reverse (unbox collecting)) 'drop)))

;; Delivers every queued line and returns the values raised along the way,
;; oldest first, instead of raising them.
(define (deliver-log-lines! [drain xgb-log-drain/raw])
  (define sink current-sink)
  (define nested (nested-lines))
  (with-handlers ([not-break? list])
    (cond
      [(not sink) '()]
      [(box? nested)
       (set-box! nested (append (reverse (drain-log-lines drain)) (unbox nested)))
       '()]
      [nested (drain-log-lines drain) '()]
      [else (deliver-batches sink (drain-log-lines drain))])))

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

  (define (drain-once lines)
    (define pending lines)
    (define drain (fake-drain lines))
    (lambda (capacity buf)
      (define-values (rc len count)
        (if (null? pending) (values xgb-ok 0 0) (drain capacity buf)))
      (when (= rc xgb-ok) (set! pending '()))
      (values rc len count)))

  (test-case "a sink's nested call's lines follow the outer call's lines"
    (define seen '())
    (with-sink (lambda (line)
                 (set! seen (cons line seen))
                 (when (equal? line "a")
                   (deliver-log-lines! (drain-once '(#"nested")))))
      (lambda () (deliver-log-lines! (drain-once '(#"a" #"b")))))
    (check-equal? (reverse seen) '("a" "b" "nested")))

  (test-case "a sink whose every nested call logs terminates"
    (define seen '())
    (define (logging-sink line)
      (set! seen (cons line seen))
      (deliver-log-lines! (drain-once (list (string->bytes/utf-8 (string-append line "+"))))))
    (define worker
      (thread (lambda ()
                (with-sink logging-sink
                  (lambda () (deliver-log-lines! (drain-once '(#"a" #"b"))))))))
    (define finished (sync/timeout 5 worker))
    (kill-thread worker)
    (check-not-false finished)
    (check-equal? (reverse seen) '("a" "b" "a+" "b+")))

  (test-case "a thread the sink starts delivers its own lines"
    (define (seen-after sink-lines)
      (define seen '())
      (define (logging-sink line)
        (set! seen (cons line seen))
        (unless (regexp-match? #rx"worker" line)
          (define worker
            (thread (lambda () (deliver-log-lines! (drain-once '(#"worker"))))))
          (check-not-false (sync/timeout 5 worker))))
      (with-sink logging-sink
        (lambda () (deliver-log-lines! (drain-once sink-lines))))
      (reverse seen))
    (check-equal? (seen-after '(#"a" #"b")) '("a" "worker" "b" "worker")))

  (test-case "a thread the sink starts for a nested line delivers its own lines"
    (define seen '())
    (define (logging-sink line)
      (set! seen (cons line seen))
      (match line
        ["a" (deliver-log-lines! (drain-once '(#"nested")))]
        ["nested"
         (check-not-false
          (sync/timeout 5 (thread (lambda () (deliver-log-lines! (drain-once '(#"worker")))))))]
        [_ (void)]))
    (with-sink logging-sink
      (lambda () (deliver-log-lines! (drain-once '(#"a")))))
    (check-equal? (reverse seen) '("a" "nested" "worker")))

  (test-case "a failed drain is returned, not dropped"
    (define raised
      (with-sink void
        (lambda () (deliver-log-lines! (lambda (_capacity _buf) (values 1 0 0))))))
    (check-match raised (list (? exn:fail? (app exn-message (regexp #rx"rc=1")))))))
