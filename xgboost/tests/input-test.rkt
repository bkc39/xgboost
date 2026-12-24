#lang racket/base

;; Laws of the constructors and the input that they accept.

(module+ test
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in racket/runtime-path define-runtime-module-path-index)
           rackunit
           (only-in "../main.rkt"))

  (define-runtime-module-path-index main "../main.rkt")

  (define old-names
    '(make-dmatrix
      make-dmatrix-from-csr
      make-dmatrix-from-csc
      make-dmatrix-from-columnar
      make-dmatrix-from-uri
      make-booster
      predict-from-dense
      predict-from-csr
      predict-from-columnar
      save-model-to-bytes
      load-model-from-bytes
      eval-one-iter
      xgboost-get-global-config))

  (define exported
    (let-values ([(variables macros) (module->exports (module-path-index-resolve main))])
      (for*/list ([phase (in-list (append variables macros))]
                  [export (in-list (cdr phase))])
        (car export))))

  (test-case "no renamed function is exported under its old name"
    (check-not-false (memq 'train exported))
    (check-equal? (filter (lambda (name) (memq name exported)) old-names) '())))
