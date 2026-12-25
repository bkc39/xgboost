#lang racket/base

;; Booster prediction.
;;
;; `booster-predict` runs against an existing DMatrix; the `*-from-dense`,
;; `*-from-csr`, and `*-from-columnar` variants are inplace-prediction APIs
;; that take buffers directly without constructing a DMatrix.  `#:who` names the
;; function that errors are about; only the high-level API gives it.

(require ffi/unsafe
         ffi/vector
         (only-in racket/match match-define)
         (only-in "../array-interface.rkt" columnar-array-interface with-array-interfaces)
         (only-in "../dmatrix/ops.rkt" dmatrix-nrow)
         "../error.rkt"
         "../raw/booster.rkt"
         (only-in "kept-predictions.rkt" end-use! follow-margin! part-used! start-use!)
         (only-in "output-widths.rkt" keep-output-width! learn-output-width! output-width))

(provide booster-predict
         booster-predict-from-dense
         booster-predict-from-csr
         booster-predict-from-columnar)

(define all-rounds '(0 . 0))

;; A prediction for training may have a second native call only if there are no
;; rounds, and that is `untrained`, which draws no random numbers.
(define (copy-prediction-result who b output rows raw #:untrained [untrained #f])
  (define (attempt predict buf)
    (define-values (rc shape dim) (xgb-probe who (predict buf)))
    (values rc (prediction-shape shape dim)))
  (define width
    (if untrained
        (learn-output-width! who b output)
        (output-width b output)))
  (define guess (max 1 (* rows width)))
  (define buf (make-f32vector guess))
  (define-values (rc shape) (attempt raw buf))
  (define len (apply * shape))
  (when (positive? rows)
    (keep-output-width! b output (quotient len rows)))
  (cond
    [(and (= rc xgb-ok) (= len guess)) (values buf shape)]
    [(= rc xgb-ok)
     (define trimmed (make-f32vector len))
     (memcpy (f32vector->cpointer trimmed) (f32vector->cpointer buf) len _float)
     (values trimmed shape)]
    [(and untrained (positive? (xgb-check who (xgb-booster-boosted-rounds/raw b))))
     (error who "expected at most ~a values for each row, got a prediction of shape ~a" width shape)]
    [else
     (define buf2 (make-f32vector len))
     (define-values (rc2 shape2) (attempt (or untrained raw) buf2))
     (unless (and (= rc2 xgb-ok) (equal? shape2 shape))
       (error who "expected a prediction of shape ~a, got ~a" shape shape2))
     (values buf2 shape)]))

(define (booster-predict h dmat
                         #:who [who 'booster-predict]
                         #:output [output 'value]
                         #:iteration-range [iteration-range all-rounds]
                         #:training? [training? #f])
  (match-define (cons begin end) iteration-range)
  (define rows (dmatrix-nrow dmat))
  (define ((raw drop-trees?) buf)
    (xgb-booster-predict/raw h output begin end dmat drop-trees? buf))
  (cond
    ;; XGBoost keeps these only.  Of these only, a dart booster drops trees, and
    ;; draws them again in each call.
    [(memq output '(value margin))
     (define all? (equal? iteration-range all-rounds))
     (define use (start-use! who h dmat))
     (define ((raw-use drop-trees?) buf)
       (begin0 ((raw drop-trees?) buf)
               (unless all?
                 (part-used! h dmat))))
     (define-values (predictions shape)
       (copy-prediction-result who h output rows (raw-use training?)
                               #:untrained (and training? (raw-use #f))))
     (end-use! use (and all? (output-width h output)))
     (values predictions shape)]
    [else
     (follow-margin! who h dmat)
     (copy-prediction-result who h output rows (raw training?))]))

(define (booster-predict-from-dense h data nrow ncol
                                    #:who [who 'booster-predict-from-dense]
                                    #:missing [missing +nan.0]
                                    #:output [output 'value]
                                    #:iteration-range [iteration-range all-rounds]
                                    #:base-margin [margin #f])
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
                                  #:who [who 'booster-predict-from-csr]
                                  #:missing [missing +nan.0]
                                  #:output [output 'value]
                                  #:iteration-range [iteration-range all-rounds]
                                  #:base-margin [margin #f])
  (match-define (cons begin end) iteration-range)
  (copy-prediction-result
   who
   h
   output
   (sub1 (u64vector-length indptr))
   (lambda (buf)
     (xgb-booster-predict-from-csr/raw h output begin end
                                       indptr indices data ncol missing margin buf))))

(define (booster-predict-from-columnar h columns
                                       #:who [who 'booster-predict-from-columnar]
                                       #:missing [missing +nan.0]
                                       #:output [output 'value]
                                       #:iteration-range [iteration-range all-rounds]
                                       #:base-margin [margin #f])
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
