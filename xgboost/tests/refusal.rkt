#lang racket/base

(require (for-syntax racket/base)
         (only-in racket/contract/combinator exn:fail:contract:blame?)
         (only-in racket/string string-prefix?)
         rackunit
         syntax/parse/define)

(provide check-refused
         refused)

;; Checks that `thunk` is refused by `who`, with every one of `patterns` in the
;; message, by a contract that blames the caller (kind 'contract) or not
;; (kind 'read).
(define (check-refused kind who patterns thunk)
  (define (refused? e)
    (and (exn:fail:contract? e)
         (eq? (exn:fail:contract:blame? e) (eq? kind 'contract))))
  (define e (with-handlers ([exn:fail? values]) (thunk)))
  (with-check-info (['function who] ['patterns patterns] ['raised e])
    (check-pred refused? e)
    (when (exn? e)
      (define message (exn-message e))
      (check-true (string-prefix? message (format "~a:" who)))
      (check-false (regexp-match? #rx"XGDMatrix|XGBooster|XGQuantile|XGProxy|Inconsistent|external memory" message))
      (for ([pattern (in-list patterns)])
        (check-regexp-match (if (string? pattern) (regexp-quote pattern) pattern) message)))))

(define-syntax-parse-rule (refused kind who (pattern ...) expr)
  (check-refused 'kind 'who (list pattern ...) (lambda () expr)))
