#lang racket/base

(provide call-with-custodian)

(define (call-with-custodian proc)
  (define custodian (make-custodian))
  (dynamic-wind void
                (lambda ()
                  (parameterize ([current-custodian custodian])
                    (proc)))
                (lambda () (custodian-shutdown-all custodian))))
