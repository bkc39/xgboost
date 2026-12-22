#lang racket/base

;; racket scripts/release/catalog.rkt CATALOG ZIP ...
;; writes a package catalog directory that serves the zips by path.

(require (only-in file/sha1 sha1)
         (only-in racket/file make-directory* write-to-file)
         (only-in racket/match match-define)
         (only-in racket/path file-name-from-path))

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
    (define name (path->string (path-replace-extension (file-name-from-path zip) #"")))
    (write-to-file (entry name (simplify-path (path->complete-path zip))) (build-path packages name) #:exists 'truncate)))
