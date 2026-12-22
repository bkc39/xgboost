#lang racket/base

;; Keeping native memory valid between taking an address and using it.

(require ffi/unsafe
         ffi/vector
         syntax/parse/define)

(provide current-pointer-window-hook
         with-borrowed
         cblock->f32vector
         cblock->u32vector
         cblock->u64vector)

;; Test-only: called inside every window in which a collection must not
;; invalidate the address in flight.
(define current-pointer-window-hook (make-parameter void))

;; `call` returns pointers into memory that `owner`'s finalizer frees; `owner`
;; stays reachable until `body` has copied out of them.  Inside `xgb-check`, so
;; that a log callback cannot change that memory before the copy.
(define-syntax-parse-rule (with-borrowed owner:expr ([(name:id ...) call:expr])
                            body:expr ...+)
  (let ([kept owner])
    (define-values (name ...) call) ;; noqa
    ((current-pointer-window-hook))
    (begin0 (let () body ...)
            (void/reference-sink kept))))

(define-syntax-parse-rule (define-cblock-copier name make-vec vec->cpointer type) ;; noqa
  (define (name ptr n) ;; noqa
    (cond
      [(and ptr (positive? n))
       (define vec (make-vec n))
       (memcpy (vec->cpointer vec) ptr n type)
       vec]
      [else (make-vec 0)])))

(define-cblock-copier cblock->f32vector make-f32vector f32vector->cpointer _float)
(define-cblock-copier cblock->u32vector make-u32vector u32vector->cpointer _uint32)
(define-cblock-copier cblock->u64vector make-u64vector u64vector->cpointer _uint64)
