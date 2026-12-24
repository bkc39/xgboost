#lang racket/base

(require (only-in file/sha1 bytes->hex-string))

(provide file-sha256)

(define (file-sha256 path)
  (bytes->hex-string (call-with-input-file* path sha256-bytes)))
