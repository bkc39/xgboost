#lang racket/base

;; Booster prediction.
;;
;; `booster-predict` runs against an existing DMatrix; the `*-from-dense`,
;; `*-from-csr`, and `*-from-columnar` variants are inplace-prediction APIs
;; that take buffers directly without constructing a DMatrix.

(require ffi/unsafe
         ffi/vector
         (only-in racket/match match-define)
         (only-in "../array-interface.rkt" columnar-array-interface with-array-interfaces)
         (only-in "../dmatrix/ops.rkt" dmatrix-nrow)
         "../error.rkt"
         "../raw/booster.rkt"
         (only-in "kept-predictions.rkt" follow-margin! keep-part! keep-whole!))

(provide booster-predict
         booster-predict-from-dense
         booster-predict-from-csr
         booster-predict-from-columnar)

(define all-rounds '(0 . 0))

(define (copy-prediction-result who guess raw)
  (define (attempt buf)
    (define-values (rc shape dim) (xgb-probe who (raw buf)))
    (values rc (prediction-shape shape dim)))
  (define buf (make-f32vector guess))
  (define-values (rc shape) (attempt buf))
  (define len (apply * shape))
  (cond
    [(and (= rc xgb-ok) (= len guess)) (values buf shape)]
    [(= rc xgb-ok)
     (define trimmed (make-f32vector len))
     (memcpy (f32vector->cpointer trimmed) (f32vector->cpointer buf) len _float)
     (values trimmed shape)]
    [else
     (define buf2 (make-f32vector len))
     (define-values (rc2 shape2) (attempt buf2))
     (unless (and (= rc2 xgb-ok) (equal? shape2 shape))
       (error who "expected a prediction of shape ~a, got ~a" shape shape2))
     (values buf2 shape)]))

(define (booster-predict h dmat
                         #:output [output 'value]
                         #:iteration-range [iteration-range all-rounds]
                         #:training? [training? #f])
  (match-define (cons begin end) iteration-range)
  (follow-margin! 'booster-predict h dmat)
  (begin0 (copy-prediction-result
           'booster-predict
           (max 1 (dmatrix-nrow dmat))
           (lambda (buf) (xgb-booster-predict/raw h output begin end dmat training? buf)))
          ;; XGBoost keeps no other output.
          (when (memq output '(value margin))
            (if (equal? iteration-range all-rounds)
                (keep-whole! h dmat)
                (keep-part! h dmat)))))

(define (booster-predict-from-dense h data nrow ncol
                                    #:missing [missing +nan.0]
                                    #:output [output 'value]
                                    #:iteration-range [iteration-range all-rounds]
                                    #:base-margin [margin #f])
  (define who 'booster-predict-from-dense)
  (unless (= (f32vector-length data) (* nrow ncol))
    (raise-argument-error who
                          (format "f32vector of length ~a (nrow*ncol)" (* nrow ncol))
                          data))
  (match-define (cons begin end) iteration-range)
  (copy-prediction-result
   who
   nrow
   (lambda (buf)
     (xgb-booster-predict-from-dense/raw h output begin end data nrow ncol missing margin buf))))

(define (booster-predict-from-csr h indptr indices data ncol
                                  #:missing [missing +nan.0]
                                  #:output [output 'value]
                                  #:iteration-range [iteration-range all-rounds]
                                  #:base-margin [margin #f])
  (match-define (cons begin end) iteration-range)
  (copy-prediction-result
   'booster-predict-from-csr
   (max 1 (sub1 (u64vector-length indptr)))
   (lambda (buf)
     (xgb-booster-predict-from-csr/raw h output begin end
                                       indptr indices data ncol missing margin buf))))

(define (booster-predict-from-columnar h columns
                                       #:missing [missing +nan.0]
                                       #:output [output 'value]
                                       #:iteration-range [iteration-range all-rounds]
                                       #:base-margin [margin #f])
  (define who 'booster-predict-from-columnar)
  (define nrow (f32vector-length (car columns)))
  (for ([col (in-list columns)])
    (unless (= (f32vector-length col) nrow)
      (error who "all columns must have the same length")))
  (match-define (cons begin end) iteration-range)
  (with-array-interfaces ([columns-json (columnar-array-interface columns nrow)])
    (copy-prediction-result
     who
     (max 1 nrow)
     (lambda (buf)
       (xgb-booster-predict-from-columnar/raw h output begin end
                                              columns-json nrow missing margin buf)))))
