#lang racket/base

;; High-level prediction.
;;
;; `predict` runs against a DMatrix, which it makes from raw data; the
;; `inplace-predict*` variants do without one.  `#:as` selects the form of the
;; result: nested lists (default), the f32vector, or that with its shape.

(require (only-in ffi/vector f32vector f32vector-length f32vector-ref)
         (only-in racket/match match)
         syntax/parse/define
         (prefix-in foreign:
                    (only-in "../foreign.rkt"
                             booster-num-feature
                             dmatrix-cols
                             dmatrix-set-float-info!
                             dmatrix?))
         (prefix-in foreign: "../foreign/booster/predict.rkt")
         (only-in "booster.rkt" booster-best-iteration)
         "dmatrix.rkt"
         "features.rkt"
         "input.rkt")

(provide (struct-out predictions)
         inplace-predict
         inplace-predict-columns
         inplace-predict-csr
         predict)

(struct predictions (vector shape) #:transparent)

;; The numbers of `vector` from `start` on, in lists nested as `shape`.
(define (nested vector shape [start 0])
  (match shape
    [(list n)
     (for/list ([i (in-range start (+ start n))])
       (f32vector-ref vector i))]
    [(cons n row-shape)
     (define size (apply * row-shape))
     (for/list ([i (in-range n)])
       (nested vector row-shape (+ start (* i size))))]))

(define (present vector shape as)
  (case as
    [(list) (nested vector shape)]
    [(f32vector) vector]
    ;; Without rows, XGBoost may give (0 K).
    [else (predictions vector (if (eqv? (car shape) 0) '(0) shape))]))

(define-syntax-parse-rule (shaped prediction:expr as:expr) ;; noqa
  (let-values ([(vector shape) prediction])
    (present vector shape as)))

;; Reads X for the model: its columns are the model's, or X has no names.
(define (read-for-model s b X ncol columns missing validate-features? margin)
  (define used (used-columns margin))
  (define names (and (named-data? X) (feature-names X columns used)))
  (when (and names validate-features?)
    (check-names s (model-names b) names))
  (define data
    (data->dense s X #:ncol ncol #:columns columns #:exclude used #:missing missing))
  (check-width s (foreign:booster-num-feature b) (dense-ncol data))
  data)

(define (read-margin s margin X)
  (and margin
       (row-values->f32vector (struct-copy subject s [what "#:base-margin"]) margin X 'finite)))

(define (matrix-for-model s b X ncol columns missing validate-features? margin output)
  (cond
    [(foreign:dmatrix? X)
     (when validate-features?
       (check-names s (model-names b) (matrix-names X)))
     (check-width s (foreign:booster-num-feature b) (foreign:dmatrix-cols X)
                  #:narrower? (memq output '(value margin leaf)))
     X]
    [else
     (define data (read-for-model s b X ncol columns missing validate-features? margin))
     (define dm (dense->dmatrix data missing))
     (define margins (read-margin s margin X))
     (when (and margins (positive? (f32vector-length margins)))
       (foreign:dmatrix-set-float-info! dm "base_margin" margins))
     dm]))

(define (rounds-used b range)
  (if (eq? range 'best) (cons 0 (add1 (booster-best-iteration b))) range))

(define (predict b X
                 #:ncol [ncol #f]
                 #:columns [columns #f]
                 #:missing [missing +nan.0]
                 #:validate-features? [validate-features? #t]
                 #:base-margin [margin #f]
                 #:output [output 'value]
                 #:iteration-range [range '(0 . 0)]
                 #:as [as 'list])
  (define who 'predict)
  (define iteration-range (rounds-used b range))
  (define dm
    (matrix-for-model (subject who "X" '())
                      b X ncol columns missing validate-features? margin output))
  (shaped (foreign:booster-predict b dm
                                   #:who who
                                   #:output output
                                   #:iteration-range iteration-range)
          as))

(define (inplace-predict b X
                         #:ncol [ncol #f]
                         #:columns [columns #f]
                         #:missing [missing +nan.0]
                         #:validate-features? [validate-features? #t]
                         #:base-margin [margin #f]
                         #:output [output 'value]
                         #:iteration-range [range '(0 . 0)]
                         #:as [as 'list])
  (define who 'inplace-predict)
  (define iteration-range (rounds-used b range))
  (define s (subject who "X" '()))
  (define data (read-for-model s b X ncol columns missing validate-features? margin))
  (define margins (read-margin s margin X))
  (shaped (if (zero? (dense-nrow data))
              (values (f32vector) '(0))
              (foreign:booster-predict-from-dense b
                                                  (dense-values data)
                                                  (dense-nrow data)
                                                  (dense-ncol data)
                                                  #:who who
                                                  #:missing (missing->flonum missing)
                                                  #:base-margin margins
                                                  #:output output
                                                  #:iteration-range iteration-range))
          as))

(define (inplace-predict-csr b indptr indices values ncol
                             #:missing [missing +nan.0]
                             #:validate-features? [_validate-features? #t]
                             #:base-margin [margin #f]
                             #:output [output 'value]
                             #:iteration-range [range '(0 . 0)]
                             #:as [as 'list])
  (define who 'inplace-predict-csr)
  (define iteration-range (rounds-used b range))
  (check-values (subject who "values" '()) values missing)
  (define s (subject who "the matrix" '()))
  (check-width s (foreign:booster-num-feature b) ncol)
  (shaped (foreign:booster-predict-from-csr b indptr indices values ncol
                                            #:who who
                                            #:missing (missing->flonum missing)
                                            #:base-margin (read-margin s margin #f)
                                            #:output output
                                            #:iteration-range iteration-range)
          as))

(define (inplace-predict-columns b columns
                                 #:missing [missing +nan.0]
                                 #:validate-features? [_validate-features? #t]
                                 #:base-margin [margin #f]
                                 #:output [output 'value]
                                 #:iteration-range [range '(0 . 0)]
                                 #:as [as 'list])
  (define who 'inplace-predict-columns)
  (define iteration-range (rounds-used b range))
  (define s (subject who "columns" '()))
  (check-columns s columns missing)
  (check-width s (foreign:booster-num-feature b) (length columns))
  (shaped (foreign:booster-predict-from-columnar b columns
                                                 #:who who
                                                 #:missing (missing->flonum missing)
                                                 #:base-margin (read-margin s margin #f)
                                                 #:output output
                                                 #:iteration-range iteration-range)
          as))
