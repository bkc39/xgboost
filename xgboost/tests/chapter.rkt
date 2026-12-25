#lang racket/base

;; The examples of a chapter of the guide, run as when the manual is built.

(require (for-syntax racket/base)
         (only-in racket/format ~a)
         (only-in racket/list append-map)
         (only-in racket/match match)
         (only-in racket/runtime-path define-runtime-path)
         rackunit
         (only-in scribble/reader read-inside)
         "../scribblings/utils.rkt")

(provide call-with-chapter)

(define-runtime-path guide "../scribblings/guide")

(define (chapter-examples name)
  (define body
    (call-with-input-file (build-path guide (~a name ".scrbl"))
      (lambda (in)
        (read-line in 'any)
        (read-inside in))))
  (append-map (lambda (part)
                (match part
                  [`(examples #:eval ev #:label #f . ,forms) forms]
                  [_ '()]))
              body))

;; Runs the examples in order, where a comparison must be true, then calls `proc` with
;; their evaluator.
(define (call-with-chapter name proc)
  (define ev (make-xgboost-eval))
  (dynamic-wind
   void
   (lambda ()
     (for ([form (in-list (chapter-examples name))])
       (match form
         [`(code:comment . ,_) (void)]
         [`(eval:error ,wrong) (check-exn exn:fail? (lambda () (ev wrong)))]
         [`(,(or 'equal? '= '<) . ,_) (check-true (ev form) (~a form))]
         [_ (ev form)]))
     (proc ev))
   (lambda () (close-xgboost-eval ev))))
