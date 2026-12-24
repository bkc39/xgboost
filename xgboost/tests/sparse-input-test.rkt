#lang racket/base

;; XGBoost trusts the offsets and indices of CSR and CSC input, and reads or
;; writes outside its buffers when they are wrong; the shim checks them.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/math nan?)
           rackunit
           (submod "../foreign.rkt" unsafe)
           (only-in "../foreign/array-interface.rkt"
                    f32-array-interface
                    u32-array-interface
                    u64-array-interface
                    with-array-interfaces)
           "../main.rkt")

  ;; Each row: indptr, indices and values of a matrix of size 2 the other way,
  ;; and what is wrong with it.
  (define malformed
    `([(0 100000000 2) (0 1) (1.0 2.0) #rx"indptr\\[2\\] is 2, but indptr\\[1\\] is 100000000"]
      [(0 2 1 2) (0 1) (1.0 2.0) #rx"indptr\\[2\\] is 1, but indptr\\[1\\] is 2"]
      [(1 1 2) (0 1) (1.0 2.0) #rx"indptr\\[0\\] is 1, not 0"]
      [(0 1 3) (0 1) (1.0 2.0) #rx"indptr\\[2\\] is 3, but data has length 2"]
      [(0 1) (0 1) (1.0 2.0) #rx"indptr\\[1\\] is 1, but data has length 2"]
      [(0 1 2) (0) (1.0 2.0) #rx"indices has length 1, but data has length 2"]
      [(0 1 2) (0 2) (1.0 2.0) #rx"indices\\[1\\] is 2, but (ncol|nrow) is 2"]
      [(0 1 2) (4294967295 1) (1.0 2.0) #rx"indices\\[0\\] is 4294967295, but (ncol|nrow) is 2"]))

  (define (check-refused who use)
    (for ([row (in-list malformed)])
      (define-values (indptr indices data problem) (apply values row))
      (with-check-info (['indptr indptr] ['indices indices])
        (check-exn
         (lambda (e)
           (and (exn:fail:contract? e)
                (regexp-match? problem (exn-message e))
                (regexp-match? (format "^~a: " who) (exn-message e))))
         (lambda ()
           (use (list->u64vector indptr) (list->u32vector indices) (list->f32vector data)))))))

  (define booster
    (train (dmatrix '((0.0 1.0) (1.0 0.0)) #:labels '(0.0 1.0))
           #:params (hash "verbosity" 0)
           #:rounds 1))

  (test-case "csr->dmatrix refuses malformed input"
    (check-refused 'dmatrix-create-from-csr
                   (lambda (indptr indices data)
                     (csr->dmatrix indptr indices data 2))))

  (test-case "csc->dmatrix refuses malformed input"
    (check-refused 'dmatrix-create-from-csc
                   (lambda (indptr indices data)
                     (csc->dmatrix indptr indices data 2))))

  (test-case "inplace-predict-csr refuses malformed input"
    (check-refused 'booster-predict-from-csr
                   (lambda (indptr indices data)
                     (inplace-predict-csr booster indptr indices data 2))))

  (test-case "an empty indptr violates the contract"
    (define-values (indptr indices data) (values (u64vector) (u32vector) (f32vector)))
    (check-exn #rx"^csr->dmatrix: .*indptr is empty"
               (lambda () (csr->dmatrix indptr indices data 2)))
    (check-exn #rx"^csc->dmatrix: .*indptr is empty"
               (lambda () (csc->dmatrix indptr indices data 2)))
    (check-exn #rx"^inplace-predict-csr: .*indptr is empty"
               (lambda () (inplace-predict-csr booster indptr indices data 2))))

  (test-case "empty rows, empty columns and matrices without entries are legal"
    (define csr
      (csr->dmatrix (u64vector 0 0 2 2) (u32vector 0 1) (f32vector 1.0 2.0) 2))
    (check-equal? (list (dmatrix-rows csr) (dmatrix-cols csr)) '(3 2))
    (define csc
      (csc->dmatrix (u64vector 0 0 2 2) (u32vector 0 1) (f32vector 1.0 2.0) 2))
    (check-equal? (list (dmatrix-rows csc) (dmatrix-cols csc)) '(2 3))
    (check-equal? (dmatrix-rows (csr->dmatrix (u64vector 0) (u32vector) (f32vector) 2))
                  0)
    (check-equal? (dmatrix-rows (csr->dmatrix (u64vector 0 0) (u32vector) (f32vector) 2))
                  1)
    (define predictions
      (inplace-predict-csr booster (u64vector 0 0 2 2) (u32vector 0 1) (f32vector 1.0 0.0) 2))
    (check-equal? (length predictions) 3)
    (check-false (ormap nan? predictions))
    (check-equal? (inplace-predict-csr booster (u64vector 0) (u32vector) (f32vector) 2) '()))

  (test-case "the array-interface constructors check too, and still infer the size"
    (with-array-interfaces ([indptr (u64-array-interface (u64vector 0 1 2))]
                            [indices (u32-array-interface (u32vector 0 4))]
                            [data (f32-array-interface (f32vector 1.0 2.0) '(2))])
      (check-exn #rx"indices\\[0\\] is 0, but ncol is 0"
                 (lambda () (dmatrix-create-from-csr-array-interface indptr indices data 0)))
      (check-exn exn:fail:contract?
                 (lambda () (dmatrix-create-from-csc-array-interface indptr indices data 4)))
      (check-equal?
       (dmatrix-rows (dmatrix-create-from-csc-array-interface indptr indices data 0))
       5)
      (check-equal?
       (dmatrix-cols
        (dmatrix-create-from-csr-array-interface indptr indices data (sub1 (expt 2 64))))
       5))))
