#lang racket/base

;; "Changes since 0.3" gives a new name for each of these.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict in-dict)
           (only-in racket/list append-map)
           rackunit)

  (define renamed
    '((make-dmatrix . dmatrix)
      (make-dmatrix-from-csr . csr->dmatrix)
      (make-dmatrix-from-csc . csc->dmatrix)
      (make-dmatrix-from-columnar . columns->dmatrix)
      (make-dmatrix-from-uri . uri->dmatrix)
      (dataframe->dmatrix . dmatrix)
      (make-booster . booster)
      (predict-from-dense . inplace-predict)
      (predict-from-csr . inplace-predict-csr)
      (predict-from-columnar . inplace-predict-columns)
      (save-model-to-bytes . booster->model-bytes)
      (load-model-from-bytes . model-bytes->booster)
      (eval-one-iter . booster-eval-one-iter)
      (xgboost-get-global-config . xgboost-global-config)))

  (dynamic-require 'xgboost (void))
  (define exported
    (let-values ([(variables syntaxes) (module->exports 'xgboost)])
      (map car (append-map cdr (append variables syntaxes)))))

  (for ([(old new) (in-dict renamed)])
    (test-case (symbol->string old)
      (check-false (memq old exported))
      (check-not-false (memq new exported)))))
