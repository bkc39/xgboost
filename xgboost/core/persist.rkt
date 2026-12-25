#lang racket/base

;; High-level model persistence: filesystem save/load, full-state snapshot
;; bytes, and model bytes round-trips.  The load variants return a fresh
;; booster, so callers never construct one by hand.

(require (prefix-in foreign: "../foreign.rkt"))

(provide booster
         save-model
         load-model
         booster->model-bytes
         model-bytes->booster
         booster->bytes
         bytes->booster)

(define (booster)
  (foreign:booster-create))

(define (save-model b path)
  (foreign:booster-save-model! b (path->complete-path path)))

(define (load-model path)
  (define b (foreign:booster-create))
  (foreign:booster-load-model! b (path->complete-path path))
  b)

(define (booster->model-bytes b #:format [fmt "ubj"])
  (foreign:booster-save-model-to-bytes b #:format fmt))

(define (model-bytes->booster bs)
  (define b (foreign:booster-create))
  (foreign:booster-load-model-from-bytes! b bs)
  b)

(define (booster->bytes b)
  (foreign:booster-serialize-to-bytes b))

(define (bytes->booster bs)
  (define b (foreign:booster-create))
  (foreign:booster-unserialize-from-bytes! b bs)
  b)
