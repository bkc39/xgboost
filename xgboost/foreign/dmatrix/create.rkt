#lang racket/base

;; DMatrix constructors.
;;
;; `dmatrix-create-from-mat` and the csr / csc constructors pass their vectors
;; directly.  The array-interface variants accept XGBoost JSON
;; __array_interface__ strings, and the dense / columnar constructors encode
;; copies of Racket vectors into those strings.

(require ffi/vector
         "../array-interface.rkt"
         "../error.rkt"
         "../raw/dmatrix.rkt"
         "../structs.rkt")

(provide check-sparse-lengths
         dmatrix-create-from-mat
         dmatrix-create-from-uri
         dmatrix-create-from-dense-array-interface
         dmatrix-create-from-columnar-array-interface
         dmatrix-create-from-dense
         dmatrix-create-from-csr
         dmatrix-create-from-csc
         dmatrix-create-from-columnar)

(define (dmatrix-create-from-mat data nrow ncol [missing +nan.0])
  (define expected (* nrow ncol))
  (unless (= (f32vector-length data) expected)
    (raise-argument-error 'dmatrix-create-from-mat
                          (format "f32vector of length ~a (nrow*ncol)" expected)
                          data))
  ;; Trust the user-supplied dimensions; avoids a redundant C round-trip.
  (dmatrix-impl (xgb-handle 'dmatrix-create-from-mat
                            (xgb-dmatrix-create-from-mat/raw data nrow ncol missing))
                nrow ncol))

(define (dmatrix-create-from-uri config)
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-uri
                 (xgb-dmatrix-create-from-uri/raw config))))

(define (dmatrix-create-from-dense-array-interface data-json [config "{\"missing\":NaN}"])
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-dense-array-interface
                 (xgb-dmatrix-create-from-dense/raw data-json config))))

(define (dmatrix-create-from-columnar-array-interface data-json [config "{\"missing\":NaN}"])
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-columnar-array-interface
                 (xgb-dmatrix-create-from-columnar/raw data-json config))))

(define (dmatrix-create-from-dense data nrow ncol [missing +nan.0])
  (unless (= (f32vector-length data) (* nrow ncol))
    (raise-argument-error 'dmatrix-create-from-dense
                          (format "f32vector of length ~a (nrow*ncol)"
                                  (* nrow ncol))
                          data))
  (with-array-interfaces ([data-json (f32-array-interface data (list nrow ncol))])
    (dmatrix-create-from-dense-array-interface data-json
                                               (missing-config missing))))

;; The shim is given one length, that of `data`, and checks the rest.
(define (check-sparse-lengths who indices data)
  (define-values (n-indices n-data)
    (values (u32vector-length indices) (f32vector-length data)))
  (unless (= n-indices n-data)
    (raise-arguments-error
     who
     (format "indices has length ~a, but data has length ~a" n-indices n-data))))

(define (create-from-sparse who create indptr indices data size missing)
  (check-sparse-lengths who indices data)
  (wrap-dmatrix
   (xgb-handle who (create indptr indices data size (missing-config missing)))))

(define (dmatrix-create-from-csr indptr indices data ncol [missing +nan.0])
  (create-from-sparse 'dmatrix-create-from-csr
                      xgb-dmatrix-create-from-csr/raw
                      indptr indices data ncol missing))

(define (dmatrix-create-from-csc indptr indices data nrow [missing +nan.0])
  (create-from-sparse 'dmatrix-create-from-csc
                      xgb-dmatrix-create-from-csc/raw
                      indptr indices data nrow missing))

(define (dmatrix-create-from-columnar columns [missing +nan.0])
  (when (null? columns)
    (raise-argument-error 'dmatrix-create-from-columnar
                          "non-empty list of f32vectors"
                          columns))
  (define nrow (f32vector-length (car columns)))
  (for ([col (in-list columns)])
    (unless (= (f32vector-length col) nrow)
      (error 'dmatrix-create-from-columnar
             "all columns must have the same length")))
  (with-array-interfaces ([data-json (columnar-array-interface columns nrow)])
    (dmatrix-create-from-columnar-array-interface data-json
                                                  (missing-config missing))))
