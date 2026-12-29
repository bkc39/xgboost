#lang racket/base

(require (for-syntax racket/base)
         (only-in racket/format ~a)
         (only-in racket/list append-map)
         (only-in racket/match match match-lambda)
         (only-in racket/runtime-path define-runtime-path)
         rackunit
         (only-in scribble/reader read-inside)
         "../scribblings/utils.rkt")

(provide call-with-chapter
         chapter-body)

(define-runtime-path guide "../scribblings/guide")

(define (chapter-body name)
  (call-with-input-file (build-path guide (~a name ".scrbl"))
    (lambda (in)
      (read-line in 'any)
      (read-inside in))))

(define (chapter-examples name)
  (append-map (match-lambda
                [`(examples #:eval ev #:label #f . ,forms) forms]
                [`(examples #:hidden #:eval ev . ,forms) forms]
                [_ '()])
              (chapter-body name)))

;; Runs the examples in order, where a comparison must be true and the message of each
;; `eval:error` must match the next of `errors`, then calls `proc` with their evaluator.
(define (call-with-chapter name proc #:errors [errors '()])
  (call-with-xgboost-eval
   (lambda (ev)
     (define left
       (for/fold ([left errors]) ([form (in-list (chapter-examples name))])
         (match form
           [`(eval:error ,wrong)
            (check-pred pair? left (~a form))
            (check-exn (car left) (lambda () (ev wrong)))
            (cdr left)]
           [`(,(or 'equal? '= '<) . ,_)
            (check-true (ev form) (~a form))
            left]
           [_
            (ev form)
            left])))
     (check-equal? left '())
     (proc ev))))
