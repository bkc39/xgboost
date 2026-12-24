#lang racket/base

(require (only-in file/sha1 sha1)
         (only-in racket/file make-directory* write-to-file)
         (only-in racket/match match-define)
         (only-in racket/path file-name-from-path)
         (only-in threading ~>))

(define (entry name zip)
  (hash 'name name
        'source (path->string zip)
        'checksum (call-with-input-file* zip sha1)
        'author ""
        'description ""
        'tags '()))

(module+ main
  (match-define (vector catalog zips ...) (current-command-line-arguments))
  (define packages (build-path catalog "pkg"))
  (make-directory* packages)
  (for ([zip (in-list zips)])
    (define name (~> (file-name-from-path zip) (path-replace-extension #"") path->string))
    (define source (~> zip path->complete-path simplify-path))
    (write-to-file (entry name source) (build-path packages name) #:exists 'truncate)))
