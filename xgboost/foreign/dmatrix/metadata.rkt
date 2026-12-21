#lang racket/base

;; DMatrix metadata: setting and getting float / uint / string-feature info
;; fields (label, weight, base_margin, group, feature_name, feature_type, …).

(require ffi/unsafe
         ffi/vector
         "../array-interface.rkt"
         "../error.rkt"
         "../raw/dmatrix.rkt")

(provide dmatrix-set-float-info!
         dmatrix-set-uint-info!
         dmatrix-set-info-from-interface!
         dmatrix-set-feature-info!
         dmatrix-get-float-info
         dmatrix-get-uint-info
         dmatrix-get-feature-info
         copy-borrowed-vector)

(define (dmatrix-set-float-info! h field vals)
  (check-ok (xgb-dmatrix-set-float-info/raw h field vals)
            'dmatrix-set-float-info!))

(define (dmatrix-set-uint-info! h field vals)
  (with-array-interfaces ([vals-json (u32-array-interface vals)])
    (check-ok (xgb-dmatrix-set-info-from-interface/raw h field vals-json)
              'dmatrix-set-uint-info!)))

(define (dmatrix-set-info-from-interface! h field data-json)
  (check-ok (xgb-dmatrix-set-info-from-interface/raw h field data-json)
            'dmatrix-set-info-from-interface!))

(define (dmatrix-set-feature-info! h field vals)
  (check-ok (xgb-dmatrix-set-str-feature-info/raw h field vals)
            'dmatrix-set-feature-info!))

;; `raw` returns a pointer borrowed from `h`; copy out of it, keeping `h`
;; (whose finalizer frees that memory) reachable until the copy is done.
(define (copy-borrowed-vector who h raw make-vec vec->cpointer type)
  (define-values (rc len ptr) (raw))
  (define result
    (cond
      [(and (zero? rc) ptr (> len 0))
       (define vec (make-vec len))
       (memcpy (vec->cpointer vec) ptr len type)
       vec]
      [else (make-vec 0)]))
  (void/reference-sink h)
  (check-ok rc who)
  result)

(define (dmatrix-get-float-info h field)
  (copy-borrowed-vector 'dmatrix-get-float-info h
                        (lambda () (xgb-dmatrix-get-float-info/raw h field))
                        make-f32vector f32vector->cpointer _float))

(define (dmatrix-get-uint-info h field)
  (copy-borrowed-vector 'dmatrix-get-uint-info h
                        (lambda () (xgb-dmatrix-get-uint-info/raw h field))
                        make-u32vector u32vector->cpointer _uint32))

(define (dmatrix-get-feature-info h field)
  (define-values (rc len _count)
    (xgb-dmatrix-get-str-feature-info/raw h field 0 (make-bytes 0)))
  (cond
    [(zero? rc) '()]
    [(= rc 2)
     (define buf (make-bytes len))
     (define-values (rc2 len2 count2)
       (xgb-dmatrix-get-str-feature-info/raw h field len buf))
     (check-ok rc2 'dmatrix-get-feature-info)
     (unless (= len2 len)
       (error 'dmatrix-get-feature-info
              "expected ~a bytes, got ~a" len len2))
     (nul-separated-bytes->strings buf count2)]
    [else (check-ok rc 'dmatrix-get-feature-info)]))
