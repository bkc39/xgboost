#lang racket/base

(require (only-in racket/match match)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path)

(provide (struct-out cuda-wheel)
         (struct-out wheel-member)
         cuda-wheel-name
         cuda-xgboost-version
         current-cuda-wheels
         most-compatible-wheel
         runs-with?
         version->string)

;; cuda: its major version; driver: the first NVIDIA driver for it;
;; oldest-gpu: ten times the lowest compute capability it has code for.
(struct cuda-wheel (version cuda driver oldest-gpu url sha256 size members) #:transparent)

(struct wheel-member (path sha256 size) #:transparent)

(define-runtime-path cuda-12-pin "cuda-12-wheel.rktd")
(define-runtime-path cuda-13-pin "cuda-13-wheel.rktd")

(define (read-cuda-wheel path)
  (match (call-with-input-file* path read)
    [(list (list 'version version)
           (list 'cuda cuda)
           (list 'driver driver)
           (list 'oldest-gpu oldest-gpu)
           (list 'url url)
           (list 'sha256 sha256)
           (list 'size size)
           (list 'members (list paths (list 'sha256 sha256s) (list 'size sizes)) ...)) ;; noqa
     (cuda-wheel version
                 cuda
                 driver
                 oldest-gpu
                 url
                 sha256
                 size
                 (map wheel-member paths sha256s sizes))]))

(define current-cuda-wheels (make-parameter (map read-cuda-wheel (list cuda-12-pin cuda-13-pin))))

;; The wheels are in the order of their CUDA, and the first runs with every driver
;; and GPU that a later one runs with.
(define (most-compatible-wheel)
  (car (current-cuda-wheels)))

(define (cuda-xgboost-version)
  (cuda-wheel-version (most-compatible-wheel)))

;; Also the value of XGBOOST_DEVICE that asks for it.
(define (cuda-wheel-name wheel)
  (format "cuda~a" (cuda-wheel-cuda wheel)))

;; version: what cuDriverGetVersion says, or #f if nothing did
(define (runs-with? wheel version)
  (or (not version) (>= version (* 1000 (cuda-wheel-cuda wheel)))))

(define (version->string version)
  (format "~a.~a" (quotient version 1000) (quotient (remainder version 1000) 10)))
