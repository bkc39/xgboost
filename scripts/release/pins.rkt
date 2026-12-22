#lang racket/base

(require (only-in racket/match match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in setup/getinfo get-info/full))

(provide (struct-out download)
         (struct-out pin)
         check-tag
         check-versions
         header-download
         native-dir
         platform-pin
         repository
         upstream-version)

(struct download (url sha256 size members) #:transparent)
(struct pin (platform image downloads) #:transparent)

(define-runtime-path pins-file "pins.rktd")
(define-runtime-path repository "../..")

(define (list->download fields)
  (match-define (list (list 'url url) (list 'sha256 sha256) (list 'size size) (cons 'members members))
    fields)
  (download url sha256 size members))

(define-values (upstream-version header-download pins)
  (match (call-with-input-file* pins-file read)
    [(list (list 'version version)
           (cons 'headers headers)
           (list 'platforms (list platforms (list 'image images) (cons 'downloads downloads)) ...))
     (values version
             (list->download headers)
             (for/list ([platform (in-list platforms)]
                        [image (in-list images)]
                        [fields (in-list downloads)])
               (pin platform image (map list->download fields))))]))

(define (platform-pin platform)
  (or (for/first ([p (in-list pins)]
                  #:when (equal? (pin-platform p) platform))
        p)
      (raise-user-error 'release "no pins for ~a" platform)))

(define (native-dir platform)
  (build-path repository "native" (string-append "xgboost-" platform)))

(define (info-ref dir key)
  ((get-info/full dir) key))

(define (check-versions)
  (define xgboost (build-path repository "xgboost"))
  (define wanted (info-ref xgboost 'native-version))
  (for ([p (in-list pins)])
    (define found (info-ref (native-dir (pin-platform p)) 'version))
    (unless (equal? found wanted)
      (raise-user-error 'release
                        "native/xgboost-~a is version ~a, but xgboost's native-version is ~a"
                        (pin-platform p)
                        found
                        wanted)))
  (values wanted (info-ref xgboost 'version)))

(define (check-tag tag native version)
  (cond
    [(equal? tag (string-append "v" native)) tag]
    [(member tag (list "" (string-append "v" version))) ""]
    [else
     (raise-user-error 'release
                       "~a names neither the native version (v~a) nor xgboost's (v~a)"
                       tag
                       native
                       version)]))

(module+ main
  (match-define (vector tag) (current-command-line-arguments))
  (define-values (native version) (check-versions))
  (printf "tag=~a\n" (check-tag tag native version)))
