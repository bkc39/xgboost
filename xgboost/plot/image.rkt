#lang racket/base

;; Pictures as files.

(require (only-in file/convertible convert)
         (only-in pict pict-height pict-width)
         (only-in racket/contract/base and/c flat-named-contract)
         (only-in racket/file call-with-atomic-output-file)
         (only-in racket/format ~a)
         (only-in racket/match match)
         (only-in racket/path normalize-path))

(provide bitmap-limit
         check-picture-size
         image-path/c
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

;; Checks a picture before it is drawn: one that is not for a file of another format must fit
;; in a bitmap. advice: what to try. details: names and values for the message.
(define (check-picture-size who width height path advice . details)
  (when (and (> (max width height) bitmap-limit) (or (not path) (png-path? path)))
    (apply raise-arguments-error who
           (~a "the picture would have more than " bitmap-limit " pixels in width or height; try "
               advice)
           (append details (list "width" width "height" height)))))

;; A picture that is too large for the format of its file is an error of `who`.
(define (check-image-size who width height path)
  (when (and (png-path? path) (> (max width height) bitmap-limit))
    (raise-arguments-error who
                           (~a "a PNG file has at most " bitmap-limit " pixels in width and height")
                           "width" width
                           "height" height
                           "file" path)))

(define (write-image who picture path)
  (check-image-size who (pict-width picture) (pict-height picture) path)
  (define bytes (convert picture (image-format path)))
  (write-file bytes (if (link-exists? path) (normalize-path path) path))
  (void))

;; A failure leaves the file as it was.
(define (write-file bytes path)
  (define new? (not (file-exists? path)))
  ;; To open it is an error if the user may not write it, and gives a new file its permissions.
  (call-with-output-file path #:exists 'append void)
  (define permissions (file-or-directory-permissions path 'bits))
  (with-handlers ([(lambda (_) new?)
                   (lambda (e)
                     (delete-file path)
                     (raise e))])
    (call-with-atomic-output-file path
                                  (lambda (out temporary)
                                    (write-bytes bytes out)
                                    (file-or-directory-permissions temporary permissions)))))
