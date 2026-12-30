#lang racket/base

;; Pictures as files.

(require (only-in file/convertible convert)
         (only-in racket/contract/base and/c flat-named-contract)
         (only-in racket/match match))

(provide image-path/c
         write-image)

;; The format of `convert` for the name of a file, or #f.
(define (image-format path)
  (match (regexp-match #rx"[^/\\]([.][^./\\]+)$" (if (path? path) (path->string path) path))
    [(list _ extension)
     (case (string-downcase extension)
       [(".png") 'png-bytes]
       [(".pdf") 'pdf-bytes]
       [(".svg") 'svg-bytes]
       [(".eps") 'eps-bytes]
       [else #f])]
    [#f #f]))

(define image-path/c (flat-named-contract 'image-path/c (and/c path-string? image-format)))

(define (write-image picture path)
  (define bytes (convert picture (image-format path)))
  (call-with-output-file path #:exists 'truncate/replace (lambda (out) (write-bytes bytes out)))
  (void))
