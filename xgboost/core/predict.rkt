#lang racket/base

;; High-level prediction.
;;
;; `predict` runs against a DMatrix, which it makes from raw data; the
;; `inplace-predict*` variants do without one.  `#:as` selects the form of the
;; result: nested lists (default), the f32vector, or that with its shape.

(require (only-in ffi/vector f32vector f32vector-length f32vector-ref)
         (only-in racket/match match match-define)
         (prefix-in foreign:
                    (only-in "../foreign.rkt"
                             dmatrix-cols
                             dmatrix-set-float-info!
                             dmatrix?))
         (prefix-in foreign: (only-in "../foreign/booster/core.rkt" booster-num-feature))
         (prefix-in foreign: "../foreign/booster/predict.rkt")
         (only-in "booster.rkt" booster-best-iteration)
         (only-in "categories.rkt"
                  booster-categories
                  check-column-codes
                  check-csr-codes
                  coding-categories
                  coding-features
                  model-coding
                  read-data)
         "dmatrix.rkt"
         "features.rkt"
         "input.rkt")

(provide (struct-out predictions)
         inplace-predict
         inplace-predict-columns
         inplace-predict-csr
         predict)

(struct predictions (vector shape) #:transparent)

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
    [else (predictions vector (match shape [(cons 0 _) '(0)] [_ shape]))]))

(define (check-features s b columns #:narrower? [narrower? #f])
  (check-width s
               (foreign:booster-num-feature b #:who (subject-who s))
               columns
               #:narrower? narrower?))

;; The categorical features of the model, for data that has codes for all of them.
(define (codes-for-model s b validate-features?)
  (define features (model-coding (subject-who s) b))
  (when (and validate-features? (pair? (coding-categories features)))
    (match-define (cons (cons name _) _) (booster-categories b #:who (subject-who s)))
    (refuse s
            (string-append "has no categories, but the model has; give a table or a DataFrame, or "
                           "a DMatrix made with #:categorical (booster-categories model)")
            "feature" name))
  features)

;; Reads X for the model: its columns are the model's, or X has no names.
(define (read-for-model s b X ncol columns missing
                        #:unseen-category unseen-category
                        #:validate-features? validate-features?
                        #:margin margin)
  (define used (used-columns margin))
  (define names (and (named-data? X) (feature-names X columns used)))
  (when (and names validate-features?)
    (check-names s (model-names b) names))
  (define features
    (if names
        (model-coding (subject-who s) b)
        (codes-for-model s b validate-features?)))
  (define data
    (read-data s X features
               #:unseen-category unseen-category
               #:ncol ncol
               #:columns columns
               #:exclude used
               #:missing missing))
  (check-features s b (dense-ncol data))
  data)

(define (read-margin s margin X)
  (and margin
       (margins->f32vector (struct-copy subject s [what "#:base-margin"]) margin X)))

(define (matrix-for-model s b X ncol columns missing output
                          #:unseen-category unseen-category
                          #:validate-features? validate-features?
                          #:margin margin)
  (cond
    [(foreign:dmatrix? X)
     (define features (model-coding (subject-who s) b))
     (when validate-features?
       (check-names s (model-names b) (matrix-names X))
       (check-categories s features b X))
     (check-features s b (foreign:dmatrix-cols X) #:narrower? (memq output '(value margin leaf)))
     X]
    [else
     (define data
       (read-for-model s b X ncol columns missing
                       #:unseen-category unseen-category
                       #:validate-features? validate-features?
                       #:margin margin))
     (define dm (dense->dmatrix data))
     (define margins (read-margin s margin X))
     (when (and margins (positive? (f32vector-length margins)))
       (foreign:dmatrix-set-float-info! dm "base_margin" margins))
     dm]))

(define (rounds-used who b range)
  (if (eq? range 'best) (cons 0 (add1 (booster-best-iteration b #:who who))) range))

(define (predict b X
                 #:ncol [ncol #f]
                 #:columns [columns #f]
                 #:missing [missing +nan.0]
                 #:unseen-category [unseen-category 'error]
                 #:validate-features? [validate-features? #t]
                 #:base-margin [margin #f]
                 #:output [output 'value]
                 #:iteration-range [range '(0 . 0)]
                 #:as [as 'list]
                 #:who [who 'predict])
  (define iteration-range (rounds-used who b range))
  (define dm
    (matrix-for-model (subject who "X" '())
                      b X ncol columns missing output
                      #:unseen-category unseen-category
                      #:validate-features? validate-features?
                      #:margin margin))
  (define-values (vector shape)
    (foreign:booster-predict b dm
                             #:who who
                             #:output output
                             #:iteration-range iteration-range))
  (present vector shape as))

(define (inplace-predict b X
                         #:ncol [ncol #f]
                         #:columns [columns #f]
                         #:missing [missing +nan.0]
                         #:unseen-category [unseen-category 'error]
                         #:validate-features? [validate-features? #t]
                         #:base-margin [margin #f]
                         #:output [output 'value]
                         #:iteration-range [range '(0 . 0)]
                         #:as [as 'list]
                         #:who [who 'inplace-predict])
  (define iteration-range (rounds-used who b range))
  (define s (subject who "X" '()))
  (define data
    (read-for-model s b X ncol columns missing
                    #:unseen-category unseen-category
                    #:validate-features? validate-features?
                    #:margin margin))
  (define margins (read-margin s margin X))
  (define-values (vector shape)
    (if (zero? (dense-nrow data))
        (values (f32vector) '(0))
        (foreign:booster-predict-from-dense b
                                            (dense-values data)
                                            (dense-nrow data)
                                            (dense-ncol data)
                                            #:who who
                                            #:missing (dense-missing data)
                                            #:base-margin margins
                                            #:output output
                                            #:iteration-range iteration-range)))
  (present vector shape as))

(define (inplace-predict-csr b indptr indices values ncol
                             #:missing [missing +nan.0]
                             #:validate-features? [validate-features? #t]
                             #:base-margin [margin #f]
                             #:output [output 'value]
                             #:iteration-range [range '(0 . 0)]
                             #:as [as 'list])
  (define who 'inplace-predict-csr)
  (define iteration-range (rounds-used who b range))
  (check-values (subject who "values" '()) values missing)
  (define s (subject who "the matrix" '()))
  (check-features s b ncol)
  (define features (codes-for-model s b validate-features?))
  (define-values (vector shape)
    (foreign:booster-predict-from-csr b indptr indices values ncol
                                      #:who who
                                      #:missing (missing->flonum missing)
                                      #:base-margin (read-margin s margin #f)
                                      #:output output
                                      #:iteration-range iteration-range))
  (check-csr-codes s indptr indices values (coding-features features) missing)
  (present vector shape as))

(define (inplace-predict-columns b columns
                                 #:missing [missing +nan.0]
                                 #:validate-features? [validate-features? #t]
                                 #:base-margin [margin #f]
                                 #:output [output 'value]
                                 #:iteration-range [range '(0 . 0)]
                                 #:as [as 'list])
  (define who 'inplace-predict-columns)
  (define iteration-range (rounds-used who b range))
  (define s (subject who "columns" '()))
  (check-columns s columns missing)
  (check-features s b (length columns))
  (check-column-codes s columns (coding-features (codes-for-model s b validate-features?)) missing)
  (define-values (vector shape)
    (foreign:booster-predict-from-columnar b columns
                                           #:who who
                                           #:missing (missing->flonum missing)
                                           #:base-margin (read-margin s margin #f)
                                           #:output output
                                           #:iteration-range iteration-range))
  (present vector shape as))
