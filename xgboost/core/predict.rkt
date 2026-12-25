#lang racket/base

;; High-level prediction.
;;
;; `predict` runs against a DMatrix, which it makes from raw data; the
;; `inplace-predict*` variants do without one.  `#:as` selects the result shape —
;; a plain list (default) or the underlying f32vector.

(require (only-in ffi/vector f32vector f32vector->list)
         syntax/parse/define
         (prefix-in foreign: "../foreign.rkt")
         (only-in "booster.rkt" booster-best-iteration)
         "dmatrix.rkt"
         "features.rkt"
         "input.rkt")

(provide inplace-predict
         inplace-predict-columns
         inplace-predict-csr
         predict)

(define-syntax-parse-rule (shaped prediction:expr as:expr) ;; noqa
  (let-values ([(predictions _shape) prediction])
    (if (eq? as 'list) (f32vector->list predictions) predictions)))

;; Reads X for the model: its columns are the model's, or X has no names.
(define (read-for-model s b X ncol columns missing validate-features?)
  (define names (and (named-data? X) (feature-names X columns '())))
  (when (and names validate-features?)
    (check-names s (model-names b) names))
  (define data
    (data->dense s X #:ncol ncol #:columns columns #:exclude '() #:missing missing))
  (check-width s (foreign:booster-num-feature b) (dense-ncol data))
  data)

(define (matrix-for-model s b X ncol columns missing validate-features?)
  (cond
    [(foreign:dmatrix? X)
     (when validate-features?
       (check-names s (model-names b) (matrix-names X)))
     (check-width s (foreign:booster-num-feature b) (foreign:dmatrix-cols X) #:narrower? #t)
     X]
    [else
     (dense->dmatrix (read-for-model s b X ncol columns missing validate-features?) missing)]))

;; The number of rounds that predict; 0 for all.
(define (rounds-used b end)
  (if (eq? end 'best) (add1 (booster-best-iteration b)) end))

(define (predict b X
                 #:ncol [ncol #f]
                 #:columns [columns #f]
                 #:missing [missing +nan.0]
                 #:validate-features? [validate-features? #t]
                 #:output [output 'value]
                 #:iteration-end [end 0]
                 #:as [as 'list])
  (define iteration-end (rounds-used b end))
  (define dm
    (matrix-for-model (subject 'predict "X" '()) b X ncol columns missing validate-features?))
  (shaped (foreign:booster-predict b dm
                                   #:output output
                                   #:iteration-range (cons 0 iteration-end))
          as))

(define (inplace-predict b X
                         #:ncol [ncol #f]
                         #:columns [columns #f]
                         #:missing [missing +nan.0]
                         #:validate-features? [validate-features? #t]
                         #:output [output 'value]
                         #:iteration-end [end 0]
                         #:as [as 'list])
  (define iteration-end (rounds-used b end))
  (define s (subject 'inplace-predict "X" '()))
  (define data (read-for-model s b X ncol columns missing validate-features?))
  (shaped (if (zero? (dense-nrow data))
              (values (f32vector) '(0))
              (foreign:booster-predict-from-dense b
                                                  (dense-values data)
                                                  (dense-nrow data)
                                                  (dense-ncol data)
                                                  #:missing (missing->flonum missing)
                                                  #:output output
                                                  #:iteration-range (cons 0 iteration-end)))
          as))

(define (inplace-predict-csr b indptr indices values ncol
                             #:missing [missing +nan.0]
                             #:output [output 'value]
                             #:iteration-end [end 0]
                             #:as [as 'list])
  (define who 'inplace-predict-csr)
  (define iteration-end (rounds-used b end))
  (check-values (subject who "values" '()) values missing)
  (check-width (subject who "the matrix" '()) (foreign:booster-num-feature b) ncol)
  (shaped (foreign:booster-predict-from-csr b indptr indices values ncol
                                            #:missing (missing->flonum missing)
                                            #:output output
                                            #:iteration-range (cons 0 iteration-end))
          as))

(define (inplace-predict-columns b columns
                                 #:missing [missing +nan.0]
                                 #:output [output 'value]
                                 #:iteration-end [end 0]
                                 #:as [as 'list])
  (define iteration-end (rounds-used b end))
  (define s (subject 'inplace-predict-columns "columns" '()))
  (check-columns s columns missing)
  (check-width s (foreign:booster-num-feature b) (length columns))
  (shaped (foreign:booster-predict-from-columnar b columns
                                                 #:missing (missing->flonum missing)
                                                 #:output output
                                                 #:iteration-range (cons 0 iteration-end))
          as))
