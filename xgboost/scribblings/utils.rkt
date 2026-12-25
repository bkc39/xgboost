#lang racket/base

;; The evaluator of a chapter's examples.

(require (only-in racket/contract/base -> any any/c contract-out)
         (only-in racket/file delete-directory/files make-temporary-directory)
         (only-in racket/sandbox sandbox-eval-limits sandbox-memory-limit sandbox-security-guard)
         (only-in scribble/example close-eval make-base-eval))

(provide (contract-out [make-xgboost-eval (-> (-> any/c any))]
                       [close-xgboost-eval (-> (-> any/c any) void?)]))

;; It has a new directory, for the files that the examples write.
(define (make-xgboost-eval)
  (parameterize ([current-directory (make-temporary-directory "xgboost-guide-~a")]
                 [sandbox-eval-limits #f]
                 [sandbox-memory-limit #f]
                 [sandbox-security-guard current-security-guard])
    (make-base-eval #:lang 'racket/base)))

(define (close-xgboost-eval ev)
  (define directory (ev '(current-directory)))
  (close-eval ev)
  (delete-directory/files directory))
