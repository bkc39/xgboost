#lang racket/base

;; Pictures as files.

(require (only-in file/convertible convert)
         (only-in pict pict-height pict-width)
         (only-in racket/contract/base and/c flat-named-contract)
         (only-in racket/format ~a)
         (only-in racket/match match))

(provide bitmap-limit
         image-path/c
         png-path?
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

(define (png-path? path)
  (eq? (image-format path) 'png-bytes))

;; The most pixels of a bitmap of cairo, in width and height.
(define bitmap-limit 32767)

(define (write-image who picture path)
  (define format (image-format path))
  (define width (pict-width picture))
  (define height (pict-height picture))
  (when (and (png-path? path) (> (max width height) bitmap-limit))
    (raise-arguments-error who
                           (~a "a PNG file has at most " bitmap-limit " pixels in width and height")
                           "width" width
                           "height" height
                           "file" path))
  (define bytes (convert picture format))
  (call-with-output-file path #:exists 'truncate (lambda (out) (write-bytes bytes out)))
  (void))
