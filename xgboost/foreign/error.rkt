#lang racket/base

;; Every native call in the safe layer returns through `call-xgb`, which reads
;; XGBoost's error message before delivering queued log lines (a sink may call
;; XGBoost and overwrite it).
;;
;;   (xgb-check who call)   status must be 0; returns the call's other values
;;   (xgb-probe who call)   status may be 0 or 2 (size-or-fill probe); returns
;;                          every value, status first
;;   (xgb-handle who call)  the call returns a pointer; NULL is an error
;;
;; An argument the shim refuses raises exn:fail:contract; any other error is
;; XGBoost's own, and raises exn:fail.

(require (only-in racket/match == match)
         syntax/parse/define
         "log.rkt"
         (only-in "pointer.rkt" current-pointer-window-hook)
         "raw/global.rkt")

(provide xgb-check
         xgb-probe
         xgb-handle
         xgb-ok ;; noqa
         status-or-size-ok?
         copy-bytes-result
         copy-string-result
         copy-nul-separated-result
         nul-separated-bytes->strings)

(define (status-ok? status)
  (eqv? status xgb-ok))

(define (status-or-size-ok? status)
  (or (eqv? status xgb-ok) (eqv? status xgb-buffer-too-small)))

;; The shim, not XGBoost, words the errors that start with "invalid argument: ".  It
;; has no message for a result that is too large, so the last one is of another call.
(define (raise-call-error who status message)
  (match message
    [_ #:when (eqv? status xgb-buffer-too-small)
       (error who "the result does not fit its buffer")]
    [(regexp #rx"^invalid argument: (.*)$" (list _ problem)) (raise-arguments-error who problem)]
    [_ #:when status (error who "FFI call failed (rc=~a): ~a" status message)]
    [_ (error who "XGBoost returned NULL: ~a" message)]))

(define (call-xgb who ok? thunk)
  (capture-log-lines!)
  (call-with-values
   thunk
   (lambda results
     (define status (car results))
     (define failed? (not (ok? status)))
     (define message (and failed? (xgb-last-error/raw)))
     ((current-pointer-window-hook))
     (define raised (deliver-log-lines!))
     (cond
       [failed? (raise-call-error who status message)]
       [(pair? raised) (raise (car raised))]
       [else results]))))

(define (rest-values results)
  (match (cdr results)
    ['() (void)]
    [vs (apply values vs)]))

(define-syntax-parse-rule (xgb-check who call)
  (rest-values (call-xgb who status-ok? (lambda () call))))

(define-syntax-parse-rule (xgb-probe who call)
  (apply values (call-xgb who status-or-size-ok? (lambda () call))))

(define-syntax-parse-rule (xgb-handle who call)
  (car (call-xgb who values (lambda () call))))

;; `raw` is a size-or-fill call: (raw capacity buf) -> (values status len more ...).
;; The result may change between two calls, so there are calls until one fits.
;; Returns the bytes and `more`.
(define (copy-bytes-result who raw [capacity 0])
  (define buf (make-bytes capacity))
  (match (call-with-values (lambda () (xgb-probe who (raw capacity buf))) list)
    [(list* (== xgb-ok) len more)
     (apply values (if (= len capacity) buf (subbytes buf 0 len)) more)]
    [(list* _ len _) (copy-bytes-result who raw len)]))

(define (copy-string-result who raw [capacity 0])
  (bytes->string/utf-8 (copy-bytes-result who raw capacity)))

(define (nul-separated-bytes->strings bs count)
  (define len (bytes-length bs))
  (let loop ([start 0] [i 0] [acc '()])
    (cond
      [(= i count) (reverse acc)]
      [else
       (define end
         (let find-nul ([j start])
           (cond
             [(>= j len) len]
             [(zero? (bytes-ref bs j)) j]
             [else (find-nul (add1 j))])))
       (loop (add1 end)
             (add1 i)
             (cons (bytes->string/utf-8 bs #f start end) acc))])))

(define (copy-nul-separated-result who raw)
  (define-values (bs count) (copy-bytes-result who raw))
  (nul-separated-bytes->strings bs count))
