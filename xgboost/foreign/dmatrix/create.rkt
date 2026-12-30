#lang racket/base

;; DMatrix constructors.
;;
;; The constructors of vectors pass them directly, not copies.  The array-interface
;; variants accept XGBoost JSON __array_interface__ strings.  `#:who` names the
;; function that errors are about; only the high-level API gives it.

(require ffi/vector
         (only-in racket/future processor-count)
         syntax/parse/define
         (only-in "../array-interface.rkt" f32-column-table json-number missing-config)
         "../error.rkt"
         "../raw/dmatrix.rkt"
         "../structs.rkt")

(provide dmatrix-create-from-mat
         dmatrix-create-from-uri
         dmatrix-create-from-dense-array-interface
         dmatrix-create-from-columnar-array-interface
         dmatrix-create-from-dense
         dmatrix-create-from-csr
         dmatrix-create-from-csc
         dmatrix-create-from-columnar
         quantile-dmatrix-create-from-columns
         quantile-dmatrix-create-from-csc
         quantile-dmatrix-create-from-csr
         quantile-dmatrix-create-from-mat)

(define ((create-from-rows who) data nrow ncol [missing +nan.0])
  (define expected (* nrow ncol))
  (unless (= (f32vector-length data) expected)
    (raise-argument-error who (format "f32vector of length ~a (nrow*ncol)" expected) data))
  ;; Trust the user-supplied dimensions; avoids a redundant C round-trip.
  (dmatrix-impl (xgb-handle who (xgb-dmatrix-create-from-mat/raw data nrow ncol missing))
                nrow ncol '() #f (make-hasheq) #f))

(define dmatrix-create-from-mat (create-from-rows 'dmatrix-create-from-mat))
(define dmatrix-create-from-dense (create-from-rows 'dmatrix-create-from-dense))

(define (dmatrix-create-from-uri config)
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-uri
                 (xgb-dmatrix-create-from-uri/raw config))
   #:from-file? #t))

(define (dmatrix-create-from-dense-array-interface data-json [config "{\"missing\":NaN}"])
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-dense-array-interface
                 (xgb-dmatrix-create-from-dense/raw data-json config))))

(define (dmatrix-create-from-columnar-array-interface data-json [config "{\"missing\":NaN}"])
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-columnar-array-interface
                 (xgb-dmatrix-create-from-columnar/raw data-json config))))

(define (create-from-sparse who create indptr indices data size missing)
  (wrap-dmatrix
   (xgb-handle who (create indptr indices data size (missing-config missing)))))

(define (dmatrix-create-from-csr indptr indices data ncol [missing +nan.0]
                                 #:who [who 'dmatrix-create-from-csr])
  (create-from-sparse who
                      xgb-dmatrix-create-from-csr/raw
                      indptr indices data ncol missing))

(define (dmatrix-create-from-csc indptr indices data nrow [missing +nan.0]
                                 #:who [who 'dmatrix-create-from-csc])
  (create-from-sparse who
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
  (wrap-dmatrix
   (xgb-handle 'dmatrix-create-from-columnar
               (xgb-dmatrix-create-from-columns/raw (f32-column-table columns)
                                                    (length columns)
                                                    nrow
                                                    (missing-config missing)))))

(define (quantile-config max-bin missing nthread)
  (string-append "{\"missing\":" (json-number (real->double-flonum missing))
                 ",\"max_bin\":" (number->string max-bin)
                 ",\"nthread\":" (number->string (if nthread (min nthread (processor-count)) 0))
                 "}"))

;; Defines a function that creates a quantile DMatrix. `raw` takes the proxy, `ref` and,
;; last, the configuration. `set-metadata!` gets a DMatrix without data: the weights and
;; the groups shape the bins, so XGBoost needs them first.
(define-syntax-parse-rule (define-quantile-create name:id (arg:id ...) ;; noqa
                            #:rows nrow:expr
                            #:columns ncol:expr
                            (raw:id raw-arg:expr ...))
  (define (name arg ... set-metadata! ;; noqa
                #:who who
                #:max-bin max-bin
                #:missing missing
                #:ref ref
                #:nthread nthread)
    (create-quantile who nrow ncol max-bin ref set-metadata!
                     (lambda (proxy)
                       (raw proxy ref raw-arg ... (quantile-config max-bin missing nthread))))))

(define (create-quantile who nrow ncol max-bin ref set-metadata! create)
  (define proxy (xgb-handle who (xgb-proxy-dmatrix-create/raw)))
  (define (create-from-proxy)
    (set-metadata! (dmatrix-impl proxy nrow ncol '() #f (make-hasheq) #f))
    (xgb-handle who (create proxy)))
  (define h (dynamic-wind void create-from-proxy (lambda () (xgb-dmatrix-free/raw proxy))))
  (define cuts (if ref (quantile-dmatrix-impl-cuts ref) (string->uninterned-symbol "cuts")))
  (quantile-dmatrix-impl h nrow ncol '() #f (make-hasheq) #f max-bin cuts))

(define-quantile-create quantile-dmatrix-create-from-mat (values nrow ncol)
  #:rows nrow
  #:columns ncol
  (xgb-quantile-dmatrix-create-from-dense/raw values nrow ncol))

(define-quantile-create quantile-dmatrix-create-from-csr (indptr indices values ncol)
  #:rows (sub1 (u64vector-length indptr))
  #:columns ncol
  (xgb-quantile-dmatrix-create-from-csr/raw indptr indices values ncol))

(define-quantile-create quantile-dmatrix-create-from-csc (indptr indices values nrow)
  #:rows nrow
  #:columns (sub1 (u64vector-length indptr))
  (xgb-quantile-dmatrix-create-from-csc/raw indptr indices values nrow))

(define-quantile-create quantile-dmatrix-create-from-columns (columns)
  #:rows (f32vector-length (car columns))
  #:columns (length columns)
  (xgb-quantile-dmatrix-create-from-columns/raw (f32-column-table columns)
                                                (length columns)
                                                (f32vector-length (car columns))))
