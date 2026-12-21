#lang racket/base

;; Regression tests for the FFI-safety fixes in the foreign layer: buffer
;; addresses that must survive a collection, borrowed pointers that must not
;; outlive their handle, and the log sink.

(module+ test
  (require "../private/test-runtime.rkt" ; first: pin OpenMP before the FFI loads
           (only-in ffi/unsafe
                    _float malloc memset ptr-set! register-finalizer
                    void/reference-sink)
           (only-in ffi/unsafe/atomic in-atomic-mode?)
           ffi/vector
           rackunit
           "../foreign.rkt"
           (only-in "../foreign/array-interface.rkt"
                    array-interface->f32vector
                    f32-array-interface)
           (only-in "../foreign/dmatrix/metadata.rkt" copy-borrowed-vector))

  (define (churn-collector!)
    (collect-garbage 'minor)
    (collect-garbage 'major)
    (for ([_ (in-range 4000)])
      (make-f32vector 64 -7.0)))

  (test-case "array-interface JSON still addresses its data after a collection"
    (define expected (for/list ([i (in-range 64)]) (exact->inexact i)))
    (define json (f32-array-interface (list->f32vector expected) '(64)))
    (churn-collector!)
    (check-equal? (f32vector->list (array-interface->f32vector json)) expected)
    (void/reference-sink json))

  (define nrow 12)
  (define (multiclass-features)
    (list->f32vector
     (for*/list ([r (in-range nrow)] [c (in-range 2)])
       (exact->inexact (+ (* 3 (modulo r 3)) c (/ r 10))))))

  (define (make-multiclass-booster)
    (define dm (dmatrix-create-from-mat (multiclass-features) nrow 2))
    (dmatrix-set-float-info!
     dm "label"
     (list->f32vector
      (for/list ([r (in-range nrow)])
        (exact->inexact (modulo r 3)))))
    (define b (booster-create (list dm)))
    (booster-set-param! b "objective" "multi:softprob")
    (booster-set-param! b "num_class" "3")
    (booster-set-param! b "nthread" "1")
    (for ([i (in-range 5)])
      (booster-update-one-iter! b i dm))
    (values b dm))

  (test-case "in-place multiclass prediction under collector churn matches DMatrix"
    (define-values (b dm) (make-multiclass-booster))
    (define expected (f32vector->list (booster-predict b dm)))
    (check-equal? (length expected) (* 3 nrow))
    (define churner
      (thread (lambda () (let loop () (churn-collector!) (loop)))))
    (for ([_ (in-range 100)])
      (define got (booster-predict-from-dense b (multiclass-features) nrow 2))
      (check-equal? (f32vector->list got) expected))
    (kill-thread churner))

  ;; --- borrowed pointers --------------------------------------------------

  ;; A stand-in handle that owns `n` floats and poisons them when finalized,
  ;; as XGDMatrixFree does to a DMatrix's info vectors.
  (define (make-owner n)
    (define mem (malloc (* 4 n) 'raw))
    (for ([i (in-range n)]) (ptr-set! mem _float i (exact->inexact i)))
    (define owner (vector mem))
    (register-finalizer owner (lambda (_o) (memset mem 255 (* 4 n))))
    owner)

  (define (collecting-make-f32vector n)
    (for ([_ (in-range 3)])
      (collect-garbage 'major)
      (sleep 0))
    (make-f32vector n))

  (test-case "a borrowed pointer is copied before its owner can be finalized"
    (define n 16)
    (define got
      (let ([owner (make-owner n)])
        (copy-borrowed-vector 'test owner
                              (lambda () (values 0 n (vector-ref owner 0)))
                              collecting-make-f32vector f32vector->cpointer
                              _float)))
    (check-equal? (f32vector->list got)
                  (for/list ([i (in-range n)]) (exact->inexact i))))

  (test-case "quantile cuts survive their DMatrix being collected"
    (define-values (indptr data)
      (let-values ([(b dm) (make-multiclass-booster)])
        (dmatrix-get-quantile-cut dm)))
    (churn-collector!)
    (check-true (u64vector? indptr))
    (check-equal? (u64vector-ref indptr (sub1 (u64vector-length indptr)))
                  (f32vector-length data))
    (check-true (andmap (lambda (v) (= v v)) (f32vector->list data))))

  ;; --- the contracted surface ---------------------------------------------

  (test-case "pointer-parsing helpers are not exported by xgboost/foreign"
    (for ([name (in-list '(array-interface->f32vector
                           array-interface->u64vector
                           dmatrix-create-from-dense-array-interface
                           dmatrix-set-info-from-interface!))])
      (check-exn exn:fail?
                 (lambda () (dynamic-require 'xgboost/foreign name))
                 (symbol->string name))))

  (test-case "array-interface parsing rejects a negative shape or gapped strides"
    (for ([fields (in-list '("\"shape\":[0,-1]"
                             "\"shape\":[0,2],\"strides\":[16,8]"))])
      (check-exn #rx"malformed array interface"
                 (lambda ()
                   (array-interface->f32vector
                    (format "{\"data\":[0,false],\"typestr\":\"<f4\",~a}" fields)))
                 fields)))

  ;; --- log sink -----------------------------------------------------------

  (define (train-with-unused-parameter)
    (define-values (b dm) (make-multiclass-booster))
    (booster-set-param! b "nthread" "2")
    (booster-set-param! b "verbosity" "1")
    (booster-set-param! b "validate_parameters" "1")
    (booster-set-param! b "xgbcompat_unused" "1")
    (booster-update-one-iter! b 5 dm))

  (define (mentions-unused? lines)
    (for/or ([line (in-list lines)])
      (regexp-match? #rx"xgbcompat_unused" line)))

  (test-case "log lines reach the callback after the native call, outside atomic mode"
    (define seen '())
    (dynamic-wind
      void
      (lambda ()
        (xgboost-register-log-callback!
         (lambda (line)
           (churn-collector!)
           (set! seen (cons (cons line (in-atomic-mode?)) seen))))
        (train-with-unused-parameter))
      (lambda () (xgboost-register-log-callback! (lambda (_line) (void)))))
    (check-true (mentions-unused? (map car seen)))
    (check-equal? (filter cdr seen) '()))

  (test-case "unregistering releases the callback and stops delivery to it"
    (define released-calls 0)
    (define weak
      (make-weak-box (lambda (_line) (set! released-calls (add1 released-calls)))))
    (define lines '())
    (dynamic-wind
      void
      (lambda ()
        (xgboost-register-log-callback! (weak-box-value weak))
        (xgboost-register-log-callback! #f)
        (xgboost-register-log-callback! (lambda (line) (set! lines (cons line lines))))
        (train-with-unused-parameter))
      (lambda () (xgboost-register-log-callback! (lambda (_line) (void)))))
    (check-equal? released-calls 0)
    (check-true (mentions-unused? lines))
    (collect-garbage 'major)
    (check-false (weak-box-value weak))))
