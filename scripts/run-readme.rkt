#lang racket/base

;;   racket scripts/run-readme.rkt README.md
;; Runs each Racket program of the file.

(require (only-in racket/file
                  delete-directory/files
                  display-to-file
                  file->string
                  make-temporary-directory))

(module+ main
  (define readme (vector-ref (current-command-line-arguments) 0))
  (define programs
    (regexp-match* #px"(?m:^```racket\n)(.*?)(?m:^```$)" (file->string readme)
                   #:match-select cadr))
  (when (null? programs)
    (raise-user-error 'run-readme "~a has no Racket program" readme))
  (define directory (make-temporary-directory))
  (dynamic-wind
   void
   (lambda ()
     (for ([program (in-list programs)]
           [i (in-naturals)])
       (define file (build-path directory (format "program-~a.rkt" i)))
       (display-to-file program file)
       (dynamic-require file #f)))
   (lambda () (delete-directory/files directory))))
