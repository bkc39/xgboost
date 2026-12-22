#lang racket/base

(require (only-in racket/file
                  delete-directory/files
                  display-to-file
                  make-parent-directory*
                  make-temporary-directory
                  write-to-file)
         (only-in racket/path file-name-from-path)
         racket/runtime-path
         (only-in racket/system system*)
         (only-in threading ~>))

(provide call-with-temporary-directory
         compile-stub!
         put!
         stubs?
         write-program!)

(define-runtime-path stub-source "stub.c")

(define (call-with-temporary-directory proc)
  (define dir (make-temporary-directory "xgboost-test-~a"))
  (dynamic-wind void (lambda () (proc dir)) (lambda () (delete-directory/files dir))))

(define (put! text file)
  (make-parent-directory* file)
  (display-to-file text file #:exists 'truncate))

(define (write-program! file #:language [language 'racket/base] . body)
  (define name (~> file file-name-from-path (path-replace-extension #"") path->string string->symbol))
  (make-parent-directory* file)
  (write-to-file `(module ,name ,language
                    ,@body)
                 file
                 #:exists 'truncate))

(define stubs? (and (eq? (system-type 'os*) 'linux) (find-executable-path "cc") #t))

(define (compile-stub! file . flags)
  (make-parent-directory* file)
  (unless (apply system* (find-executable-path "cc") "-shared" "-fPIC" "-o" file stub-source flags)
    (error 'compile-stub! "cc failed")))
