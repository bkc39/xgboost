#lang racket/base

;; XGBoost trusts the offsets and indices of CSR and CSC input, and reads or
;; writes outside its buffers when they are wrong; the shim checks them.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/contract/combinator exn:fail:contract:blame?)
           (only-in racket/math nan?)
           rackunit
           (only-in "../foreign.rkt"
                    booster-predict-from-csr
                    dmatrix-create-from-csc
                    dmatrix-create-from-csr)
           "../main.rkt")

  ;; Each row: indptr, indices and values of a matrix of size 2 the other way,
  ;; and what is wrong with it.
  (define malformed
    `([(0 100000000 2) (0 1) (1.0 2.0) #rx"indptr\\[2\\] is 2, but indptr\\[1\\] is 100000000"]
      [(0 2 1 2) (0 1) (1.0 2.0) #rx"indptr\\[2\\] is 1, but indptr\\[1\\] is 2"]
      [(1 1 2) (0 1) (1.0 2.0) #rx"indptr\\[0\\] is 1, not 0"]
      [(0 1 3) (0 1) (1.0 2.0) #rx"indptr\\[2\\] is 3, but data has length 2"]
      [(0 1) (0 1) (1.0 2.0) #rx"indptr\\[1\\] is 1, but data has length 2"]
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
    (check-refused 'csr->dmatrix
                   (lambda (indptr indices data)
                     (csr->dmatrix indptr indices data 2))))

  (test-case "csc->dmatrix refuses malformed input"
    (check-refused 'csc->dmatrix
                   (lambda (indptr indices data)
                     (csc->dmatrix indptr indices data 2))))

  (test-case "the constructors of a quantile DMatrix refuse malformed input"
    (check-refused 'csr->quantile-dmatrix
                   (lambda (indptr indices data)
                     (csr->quantile-dmatrix indptr indices data 2)))
    (check-refused 'csc->quantile-dmatrix
                   (lambda (indptr indices data)
                     (csc->quantile-dmatrix indptr indices data 2))))

  (test-case "inplace-predict-csr refuses malformed input"
    (check-refused 'inplace-predict-csr
                   (lambda (indptr indices data)
                     (inplace-predict-csr booster indptr indices data 2))))

  (test-case "indices and values of different lengths violate the contract"
    (define-values (indptr indices data)
      (values (u64vector 0 1 2) (u32vector 0) (f32vector 1.0 2.0)))
    (define ((blames-this-module? who problem) e)
      (and (exn:fail:contract:blame? e)
           (regexp-match? (format "^~a: .*~a.*blaming: [^\n]*sparse-input-test" who problem)
                          (exn-message e))))
    (for ([(who use) (in-hash (hash 'csr->dmatrix (lambda () (csr->dmatrix indptr indices data 2))
                                    'csc->dmatrix (lambda () (csc->dmatrix indptr indices data 2))
                                    'inplace-predict-csr
                                    (lambda ()
                                      (inplace-predict-csr booster indptr indices data 2))))])
      (check-exn (blames-this-module? who "indices has length 1, but values has length 2") use))
    (for ([(who use)
           (in-hash (hash 'dmatrix-create-from-csr
                          (lambda () (dmatrix-create-from-csr indptr indices data 2))
                          'dmatrix-create-from-csc
                          (lambda () (dmatrix-create-from-csc indptr indices data 2))
                          'booster-predict-from-csr
                          (lambda () (booster-predict-from-csr booster indptr indices data 2))))])
      (check-exn (blames-this-module? who "indices has length 1, but data has length 2") use)))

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
    (define no-rows (csc->dmatrix (u64vector 0 0 0) (u32vector) (f32vector) 0))
    (check-equal? (list (dmatrix-rows no-rows) (dmatrix-cols no-rows)) '(0 2))
    (check-equal? (dmatrix-rows (csr->dmatrix (u64vector 0) (u32vector) (f32vector) 2))
                  0)
    (check-equal? (dmatrix-rows (csr->dmatrix (u64vector 0 0) (u32vector) (f32vector) 2))
                  1)
    (define predictions
      (inplace-predict-csr booster (u64vector 0 0 2 2) (u32vector 0 1) (f32vector 1.0 0.0) 2))
    (check-equal? (length predictions) 3)
    (check-false (ormap nan? predictions))
    (check-equal? (inplace-predict-csr booster (u64vector 0) (u32vector) (f32vector) 2) '()))

  (test-case "the foreign constructors still infer the size"
    (define (cols ncol)
      (dmatrix-cols (dmatrix-create-from-csr (u64vector 0 1 2) (u32vector 0 4) (f32vector 1.0 2.0)
                                             ncol)))
    (define (rows nrow)
      (dmatrix-rows (dmatrix-create-from-csc (u64vector 0 1 2) (u32vector 0 4) (f32vector 1.0 2.0)
                                             nrow)))
    (check-equal? (cols (sub1 (expt 2 64))) 5)
    (check-equal? (rows (sub1 (expt 2 64))) 5)
    (check-exn #rx"indices\\[1\\] is 4, but nrow is 4" (lambda () (rows 4)))))
