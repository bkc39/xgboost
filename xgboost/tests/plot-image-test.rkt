#lang racket/base

;; The files of pictures. A test of each format is in `plot-importance-test.rkt`.

(module+ test
  (require (only-in pict blank)
           (only-in racket/file file->bytes)
           rackunit
           "../plot/image.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory)
           (only-in "refusal.rkt" refused))

  (define (write-blank path [width 5] [height 5])
    (write-image 'draw (blank width height) path))

  (define (png? path)
    (regexp-match? #rx#"^\211PNG" (file->bytes path)))

  (define (write-old path)
    (call-with-output-file path (lambda (out) (write-bytes #"old" out))))

  (test-case "a file is overwritten, also through a link"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "a.png"))
       (write-old file)
       (write-blank file)
       (check-true (png? file))
       (define target (build-path dir "b.png"))
       (define link (build-path dir "link.png"))
       (write-old target)
       (make-file-or-directory-link target link)
       (write-blank link)
       (check-true (link-exists? link))
       (check-true (png? target)))))

  (test-case "a read-only file is kept"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "a.png"))
       (write-old file)
       (file-or-directory-permissions file #o444)
       ;; The user root may write it.
       (unless (memq 'write (file-or-directory-permissions file))
         (check-exn #rx"a[.]png" (lambda () (write-blank file)))
         (check-equal? (file->bytes file) #"old")))))

  (test-case "only a PNG file has a largest size"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "a.png"))
       (write-blank file bitmap-limit)
       (check-true (png? file))
       (define too-many (add1 bitmap-limit))
       (for ([size (in-list (list (list too-many 1) (list 1 too-many)))])
         (define-values (width height) (apply values size))
         (refused read draw ("a PNG file has at most 32767 pixels" "a.png")
                  (write-blank file width height))
         (for ([name (in-list '("a.svg" "a.pdf" "a.eps"))])
           (define other (build-path dir name))
           (write-blank other width height)
           (check-true (file-exists? other) name)))))))
