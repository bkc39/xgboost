#lang racket/base

;; Booster prediction.
;;
;; `booster-predict` runs against an existing DMatrix; the `*-from-dense`,
;; `*-from-csr`, and `*-from-columnar` variants are inplace-prediction APIs
;; that take buffers directly without constructing a DMatrix.  Each returns the
;; values, row by row, and their shape.

(require ffi/unsafe
         ffi/vector
         (only-in racket/match match-define)
         (only-in "../array-interface.rkt"
                  columnar-array-interface
                  json-number
                  with-array-interfaces)
         (only-in "../dmatrix/create.rkt" check-sparse-lengths)
         (only-in "../dmatrix/ops.rkt" dmatrix-nrow)
         "../error.rkt"
         "../raw/booster.rkt"
         (only-in "core.rkt" booster-boosted-rounds))

(provide booster-predict
         booster-predict-from-dense
         booster-predict-from-csr
         booster-predict-from-columnar)

;; XGBoost's predict-type integers, per the C API doc:
;;   0 value (default), 1 margin, 2 SHAP contribution,
;;   3 approximate SHAP, 4 SHAP interaction,
;;   5 approximate SHAP interaction, 6 leaf indices
(define output-symbol->type
  '((value               . 0)
    (margin              . 1)
    (contribs            . 2)
    (approx-contribs     . 3)
    (interactions        . 4)
    (approx-interactions . 5)
    (leaf                . 6)))

(define all-rounds '(0 . 0))

;; XGBoost requires `type`.
(define (build-predict-config output iteration-range
                              #:training? [training? #f]
                              #:missing [missing #f])
  (match-define (cons begin-round end-round) iteration-range)
  (format
   (string-append "{\"type\":~a,\"training\":~a,\"iteration_begin\":~a,"
                  "\"iteration_end\":~a,\"strict_shape\":false~a}")
   (cdr (assq output output-symbol->type))
   (if training? "true" "false")
   begin-round
   end-round
   (if missing (format ",\"missing\":~a" (json-number missing)) "")))

(define max-round (sub1 (expt 2 31)))

;; XGBoost follows a range whose begin is negative or past the last round out of
;; bounds, or whose end is negative, after narrowing both to 32 bits.  It refuses
;; any other end itself.
(define (check-rounds who booster config)
  (define (numbers key)
    (map (lambda (groups) (string->number (cadr groups)))
         (regexp-match* (pregexp (string-append "\"" key "\"[^-0-9,}]*(-?[0-9]+)"))
                        config
                        #:match-select values)))
  (define begins (numbers "iteration_begin"))
  (define ends (numbers "iteration_end"))
  (unless (andmap zero? (append begins ends))
    (define rounds (booster-boosted-rounds booster))
    (unless (and (andmap (lambda (n) (<= 0 n rounds)) begins)
                 (andmap (lambda (n) (<= 0 n max-round)) ends))
      (raise-arguments-error who
                             "the iteration range is out of bounds"
                             "begin" (if (null? begins) 0 (apply max begins))
                             "end" (if (null? ends) 0 (apply max ends))
                             "boosted rounds" rounds))))

;; An empty vector is passed as NULL, which the shim takes for no margin.
(define (check-base-margin who margin nrow)
  (when (and margin (zero? (f32vector-length margin)) (positive? nrow))
    (raise-arguments-error who
                           (format "base_margin has length 0, but there are ~a rows" nrow))))

;; `raw` takes the output vector.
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
                         #:training? [training? #f]
                         #:config [config #f])
  (define who 'booster-predict)
  (define cfg (or config (build-predict-config output iteration-range #:training? training?)))
  (check-rounds who h cfg)
  (copy-prediction-result who
                          (max 1 (dmatrix-nrow dmat))
                          (lambda (buf) (xgb-booster-predict/raw h dmat cfg buf))))

(define (booster-predict-from-dense h data nrow ncol
                                    #:missing [missing +nan.0]
                                    #:output [output 'value]
                                    #:iteration-range [iteration-range all-rounds]
                                    #:base-margin [margin #f]
                                    #:config [config #f])
  (define who 'booster-predict-from-dense)
  (unless (= (f32vector-length data) (* nrow ncol))
    (raise-argument-error who
                          (format "f32vector of length ~a (nrow*ncol)" (* nrow ncol))
                          data))
  (define cfg (or config (build-predict-config output iteration-range #:missing missing)))
  (check-rounds who h cfg)
  (check-base-margin who margin nrow)
  (copy-prediction-result
   who
   (max 1 nrow)
   (lambda (buf) (xgb-booster-predict-from-dense/raw h data nrow ncol margin cfg buf))))

(define (booster-predict-from-csr h indptr indices data ncol
                                  #:missing [missing +nan.0]
                                  #:output [output 'value]
                                  #:iteration-range [iteration-range all-rounds]
                                  #:base-margin [margin #f]
                                  #:config [config #f])
  (define who 'booster-predict-from-csr)
  (define nrow (max 0 (sub1 (u64vector-length indptr))))
  (define cfg (or config (build-predict-config output iteration-range #:missing missing)))
  (check-sparse-lengths who indices data)
  (check-rounds who h cfg)
  (check-base-margin who margin nrow)
  (copy-prediction-result
   who
   (max 1 nrow)
   (lambda (buf)
     (xgb-booster-predict-from-csr/raw h indptr indices data ncol margin cfg buf))))

(define (booster-predict-from-columnar h columns
                                       #:missing [missing +nan.0]
                                       #:output [output 'value]
                                       #:iteration-range [iteration-range all-rounds]
                                       #:base-margin [margin #f]
                                       #:config [config #f])
  (define who 'booster-predict-from-columnar)
  (when (null? columns)
    (raise-argument-error who "non-empty list of f32vectors" columns))
  (define nrow (f32vector-length (car columns)))
  (for ([col (in-list columns)])
    (unless (= (f32vector-length col) nrow)
      (error who "all columns must have the same length")))
  (define cfg (or config (build-predict-config output iteration-range #:missing missing)))
  (check-rounds who h cfg)
  (check-base-margin who margin nrow)
  (with-array-interfaces ([columns-json (columnar-array-interface columns nrow)])
    (copy-prediction-result
     who
     (max 1 nrow)
     (lambda (buf)
       (xgb-booster-predict-from-columnar/raw h columns-json nrow margin cfg buf)))))
