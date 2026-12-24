#lang racket/base

(require (only-in ffi/unsafe _fun _int _path _pointer _string -> get-ffi-obj))

(provide dlopen
         dlsym)

(define rtld-now 2)

;; -> a handle, or #f. For a bare name in place of ffi-lib, which falls back to a
;; file of that name in the current directory.
(define (dlopen file)
  ((get-ffi-obj "dlopen" #f (_fun _path _int -> _pointer)) file rtld-now))

(define (dlsym library name type)
  ((get-ffi-obj "dlsym" #f (_fun _pointer _string -> type)) library name))
