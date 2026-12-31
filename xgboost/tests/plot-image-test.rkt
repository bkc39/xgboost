#lang racket/base

;; The files of pictures. A test of each format is in `plot-importance-test.rkt`.

(module+ test
  (require (only-in compiler/find-exe find-exe)
           (only-in pict blank)
           (only-in racket/file file->bytes)
           (only-in racket/system system*)
           rackunit
           "../plot/image.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!)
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
       (check-true (png? target))
       (delete-file target)
       (write-blank link)
       (check-true (link-exists? link))
       (check-true (png? target)))))

  (define (permissions path)
    (file-or-directory-permissions path 'bits))

  (test-case "a new file has the usual permissions, and an old one keeps its own"
    (call-with-temporary-directory
     (lambda (dir)
       (define usual (build-path dir "usual"))
       (write-old usual)
       (define file (build-path dir "a.png"))
       (write-blank file)
       (check-equal? (permissions file) (permissions usual))
       (file-or-directory-permissions file #o640)
       (define own (permissions file))
       (write-blank file)
       (check-equal? (permissions file) own))))

  ;; Writes a picture of many bytes in a process whose files may have 4096.
  (define (write-too-much dir file)
    (define program (build-path dir "draw.rkt"))
    (write-program! program
                    '(require (only-in pict disk hc-append)
                              (only-in racket/list make-list)
                              xgboost/plot/image)
                    '(with-handlers ([exn:fail? (lambda (_) (exit 7))])
                       (write-image 'draw
                                    (apply hc-append (make-list 200 (disk 5)))
                                    (vector-ref (current-command-line-arguments) 0))))
    (define script "trap '' XFSZ; ulimit -f 8; \"$0\" \"$@\"; test $? = 7")
    (check-true (system* "/bin/sh" "-c" script (find-exe) program file)))

  (unless (eq? (system-type) 'windows)
    (test-case "a picture that cannot be written leaves the old one, or none"
      (call-with-temporary-directory
       (lambda (dir)
         (define pictures (build-path dir "pictures"))
         (make-directory pictures)
         (define file (build-path pictures "a.svg"))
         (write-too-much dir file)
         (check-equal? (directory-list pictures) '())
         (write-old file)
         (write-too-much dir file)
         (check-equal? (file->bytes file) #"old")
         (check-equal? (length (directory-list pictures)) 1)))))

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
