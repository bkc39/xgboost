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
         (only-in "kept-predictions.rkt" follow-margin! keep-part! keep-whole!)
         (only-in "output-widths.rkt" keep-output-width! learn-output-width! output-width))

(provide booster-predict
         booster-predict-from-dense
         booster-predict-from-csr
         booster-predict-from-columnar)

(define all-rounds '(0 . 0))

;; With `once?` a second native call is an error.
(define (copy-prediction-result who b output rows raw #:once? [once? #f])
  (define (attempt buf)
    (define-values (rc shape dim) (xgb-probe who (raw buf)))
    (values rc (prediction-shape shape dim)))
  (define width
    (if once?
        (learn-output-width! who b output)
        (output-width b output)))
  (define guess (max 1 (* rows width)))
  (define buf (make-f32vector guess))
  (define-values (rc shape) (attempt buf))
  (define len (apply * shape))
  (when (positive? rows)
    (keep-output-width! b output (quotient len rows)))
  (cond
    [(and (= rc xgb-ok) (= len guess)) (values buf shape)]
    [(= rc xgb-ok)
     (define trimmed (make-f32vector len))
     (memcpy (f32vector->cpointer trimmed) (f32vector->cpointer buf) len _float)
     (values trimmed shape)]
    [once?
     (error who "expected at most ~a values for each row, got a prediction of shape ~a" width shape)]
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
  ;; XGBoost keeps these outputs only, and drops trees for these only: each
  ;; training prediction of a dart booster draws the trees to drop again.
  (define kept? (memq output '(value margin)))
  (follow-margin! 'booster-predict h dmat)
  (begin0 (copy-prediction-result
           'booster-predict
           h
           output
           (dmatrix-nrow dmat)
           (lambda (buf) (xgb-booster-predict/raw h output begin end dmat training? buf))
           #:once? (and training? kept?))
          (when kept?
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
   h
   output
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
   h
   output
   (sub1 (u64vector-length indptr))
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
     h
     output
     nrow
     (lambda (buf)
       (xgb-booster-predict-from-columnar/raw h output begin end
                                              columns-json nrow missing margin buf)))))
