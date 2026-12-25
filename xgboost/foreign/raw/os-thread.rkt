#lang racket/base

;; The OS thread of the caller.  A thread of a parallel pool may change it.

(require ffi/unsafe)

(provide os-thread)

(define os-thread
  (get-ffi-obj "pthread_self" #f (_fun -> _uintptr)))
