#lang racket/base

;; High-level model persistence: filesystem save/load, full-state snapshot
;; bytes, and model bytes round-trips.  The load variants return a fresh
;; booster, so callers never construct one by hand.

(require (only-in racket/match match)
         (only-in threading ~>)
         (prefix-in foreign: "../foreign.rkt")
         (only-in "../foreign/structs.rkt" booster-impl-cuts set-booster-impl-cuts!))

(provide booster
         read-booster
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

;; XGBoost puts the place in its source before a problem, and after it an indented part
;; of JSON that it cannot read and a stack trace.  A message without a place is C++'s:
;; that of <filesystem> says what is wrong with the file, but one as "map::at" is about
;; something that no model lacks.
(define (reason message source)
  (match message
    [(regexp #rx"^booster-[^ ]+: (the model .*)$" (list _ problem)) problem]
    [(pregexp #px"(?s:\\[[0-9:]+\\] \\S+:[0-9]+:\\s*(.*?)\\s*(?:\n(?:    |Stack trace:).*)?$)"
              (list _ problem))
     problem]
    [(regexp #rx"filesystem error: (.*)$" (list _ problem)) problem]
    [_ #:when (bytes? source) "the bytes are not a model"]
    [_ #:when (path-string? source) "the file is not a model"]
    [_ message]))

(define (load-model! b source)
  (match source
    [(? bytes?) (foreign:booster-load-model-from-bytes! b source)]
    [(? foreign:booster?)
     (foreign:booster-unserialize-from-bytes! b (foreign:booster-serialize-to-bytes source))
     (set-booster-impl-cuts! b (booster-impl-cuts source))]
    [_ (foreign:booster-load-model! b (path->complete-path source))]))

;; -> a new booster, read from `source`: the argument `field` of `who`.
(define (read-booster who problem field source #:load [load! load-model!])
  (define b (foreign:booster-create))
  (define (refuse e)
    (raise-arguments-error who problem
                           field source
                           "reason" (~> e exn-message (reason source) unquoted-printing-string)))
  (with-handlers ([exn:fail? refuse])
    (load! b source))
  b)

(define (load-model path)
  (read-booster 'load-model "cannot load a model from the file" "path" path))

(define (booster->model-bytes b #:format [fmt "ubj"])
  (foreign:booster-save-model-to-bytes b #:format fmt))

(define (model-bytes->booster bs)
  (read-booster 'model-bytes->booster "cannot load a model from the bytes" "bytes" bs))

(define (booster->bytes b)
  (foreign:booster-serialize-to-bytes b))

(define (bytes->booster bs)
  (read-booster 'bytes->booster "cannot restore a booster from the bytes" "bytes" bs
                #:load foreign:booster-unserialize-from-bytes!))
