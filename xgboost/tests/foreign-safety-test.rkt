#lang racket/base

;; Regression tests for the FFI-safety fixes in the foreign layer: buffer
;; addresses that must survive a collection, borrowed pointers that must not
;; outlive their handle, and the log sink.

(module+ test
  (require "../private/test-runtime.rkt" ; first: pin OpenMP before the FFI loads
           (only-in ffi/unsafe void/reference-sink)
           ffi/vector
           rackunit
           "../foreign.rkt"
           (only-in "../foreign/array-interface.rkt" f32-array-interface))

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
    (kill-thread churner)))
