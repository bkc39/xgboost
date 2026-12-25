#lang racket/base

(require (only-in racket/file
                  delete-directory/files
                  display-to-file
                  file->lines
                  make-parent-directory*
                  make-temporary-directory
                  write-to-file)
         (only-in racket/match match-define)
         (only-in racket/path file-name-from-path)
         racket/runtime-path
         (only-in racket/string string-prefix? string-split)
         (only-in racket/system system*)
         syntax/parse/define
         (only-in threading ~>))

(provide call-with-temporary-directory
         compile-stub!
         predicted
         prediction-as
         process-memory
         put!
         stubs?
         write-program!)

(define-runtime-path stub-source "stub.c")

;; The values of a prediction of xgboost/foreign, without their shape.
(define-syntax-parse-rule (predicted call:expr) ;; noqa
  (let-values ([(predictions _shape) call])
    predictions))

;; A prediction of xgboost/foreign that `equal?` compares: its values, converted,
;; and its shape.
(define-syntax-parse-rule (prediction-as convert:expr call:expr) ;; noqa
  (let-values ([(predictions shape) call])
    (list (convert predictions) shape)))

(define (call-with-temporary-directory proc)
  (define dir (make-temporary-directory "xgboost-test-~a"))
  (dynamic-wind void (lambda () (proc dir)) (lambda () (delete-directory/files dir))))

;; key: a field of this file, as "VmRSS:". -> KiB, or #f on a system without the file.
(define (process-memory key)
  (define status "/proc/self/status")
  (for/first ([line (in-list (if (file-exists? status) (file->lines status) '()))]
              #:when (string-prefix? line key))
    (match-define (list _ kib _) (string-split line))
    (string->number kib)))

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
