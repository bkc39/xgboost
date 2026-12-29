#lang racket/base

(require (only-in file/unzip read-zip-directory unzip-entry)
         (only-in net/url get-pure-port/headers string->url url-host)
         (only-in net/url-connect current-https-protocol)
         (only-in racket/file
                  call-with-file-lock/timeout
                  delete-directory/files
                  make-directory*
                  make-parent-directory*)
         (only-in racket/match match match-define)
         (only-in racket/path path-only)
         (only-in racket/port copy-port)
         (only-in "cuda-library.rkt" cuda-copies cuda-copy cuda-dir)
         (only-in "cuda-wheel.rkt"
                  cuda-wheel-cuda
                  cuda-wheel-members
                  cuda-wheel-sha256
                  cuda-wheel-size
                  cuda-wheel-url
                  cuda-wheel-version
                  wheel-member-path
                  wheel-member-sha256)
         (only-in "custodian.rkt" call-with-custodian)
         (only-in "file-sha256.rkt" file-sha256))

(provide connect-timeout
         download-timeout
         fetch-cuda-library
         intact-cuda-copy
         read-timeout)

(define connect-timeout (make-parameter 30))

(define read-timeout (make-parameter 60))

;; 104 MB in it takes 29 kB/s.
(define download-timeout (make-parameter 3600))

(define (open-wheel url host)
  (define-values (in headers)
    (parameterize ([current-https-protocol 'secure])
      (get-pure-port/headers (string->url url) #:redirections 5 #:status? #t)))
  (match (regexp-match #rx"^HTTP/[0-9.]+ ([0-9]+)" headers)
    [(list _ "200") in]
    [(list _ code) (error 'download "~a answered HTTP ~a" host code)]
    [#f (error 'download "~a did not answer in HTTP" host)]))

(define (open-wheel-in-time url host)
  (define opened (make-channel))
  (thread (lambda ()
            (channel-put opened
                         (with-handlers ([exn:fail? values])
                           (open-wheel url host)))))
  (match (sync/timeout (connect-timeout) opened)
    [#f (error 'download "~a did not answer within ~a s" host (connect-timeout))]
    [(? exn:fail? e) (raise e)]
    [in in]))

;; Stops past the pinned size, for the sake of the disk.
(define (copy-wheel in out host size)
  (define buffer (make-bytes 65536))
  (define deadline (alarm-evt (+ (current-inexact-milliseconds) (* 1000 (download-timeout)))))
  (let loop ([left size])
    (match (sync/timeout (read-timeout) in deadline)
      [#f (error 'download "~a sent nothing for ~a s" host (read-timeout))]
      [ready
       #:when (eq? ready deadline)
       (error 'download "~a did not send the whole file within ~a s" host (download-timeout))]
      [_
       (match (read-bytes-avail! buffer in)
         [(? eof-object?) (void)]
         [count
          (write-bytes buffer out 0 count)
          (when (>= left count)
            (loop (- left count)))])])))

(define (download! wheel host file)
  (call-with-custodian
   (lambda ()
     (define in (open-wheel-in-time (cuda-wheel-url wheel) host))
     (call-with-output-file* file (lambda (out) (copy-wheel in out host (cuda-wheel-size wheel)))))))

(define (check-download wheel file host)
  (define size (file-size file))
  (unless (= size (cuda-wheel-size wheel))
    (error 'download "the file from ~a has ~a bytes, not ~a" host size (cuda-wheel-size wheel)))
  (define sha256 (file-sha256 file))
  (unless (equal? sha256 (cuda-wheel-sha256 wheel))
    (error 'download
           "the file from ~a has sha256 ~a, not ~a"
           host
           sha256
           (cuda-wheel-sha256 wheel))))

(define (unpack! wheel file dir)
  (define directory (read-zip-directory file))
  (for ([member (in-list (cuda-wheel-members wheel))])
    (define path (wheel-member-path member))
    (define target (build-path dir path))
    (make-parent-directory* target)
    (unzip-entry file
                 directory
                 (string->bytes/utf-8 path)
                 (lambda (_name _directory? in)
                   (call-with-output-file* target (lambda (out) (copy-port in out)))))))

(define (call-with-part part proc)
  (define (remove-part!)
    (delete-directory/files part #:must-exist? #f))
  (dynamic-wind remove-part! proc remove-part!))

(define (install! wheel dir)
  (define host (url-host (string->url (cuda-wheel-url wheel))))
  (define part (path-add-extension dir #".part" #"."))
  (printf "xgboost: downloading the CUDA ~a library of XGBoost ~a (~a MB) from ~a\n"
          (cuda-wheel-cuda wheel)
          (cuda-wheel-version wheel)
          (round (/ (cuda-wheel-size wheel) 1000000))
          host)
  (flush-output)
  (call-with-part part
                  (lambda ()
                    (define file (build-path part "wheel.zip"))
                    (make-directory* part)
                    (download! wheel host file)
                    (check-download wheel file host)
                    (unpack! wheel file part)
                    (delete-file file)
                    (delete-directory/files dir #:must-exist? #f)
                    (rename-file-or-directory part dir)))
  (printf "xgboost: installed the CUDA ~a library in ~a\n" (cuda-wheel-cuda wheel) dir))

;; The holder's own limits, or its end, free the lock.
(define (call-with-lock lock proc)
  (call-with-file-lock/timeout #f
                               'exclusive
                               proc
                               (lambda ()
                                 (displayln
                                  "xgboost: waiting for another download of the CUDA library")
                                 (flush-output)
                                 (call-with-lock lock proc))
                               #:lock-file lock
                               #:max-delay 10))

(define (intact? copy)
  (match-define (cuda-copy wheel dir) copy)
  (for/and ([member (in-list (cuda-wheel-members wheel))])
    (equal? (file-sha256 (build-path dir (wheel-member-path member))) (wheel-member-sha256 member))))

;; Of several copies a program loads the first, and never looks at the next if that
;; one is damaged.
(define (intact-cuda-copy roots wheels)
  (match (cuda-copies roots wheels)
    [(cons (? intact? copy) _) copy]
    [_ #f]))

(define (fetch-cuda-library root wheel)
  (define dir (cuda-dir root wheel))
  (define (present?)
    (intact-cuda-copy (list root) (list wheel)))
  (define (install-unless-present!)
    (unless (present?)
      (install! wheel dir)))
  (unless (present?)
    (make-directory* (path-only dir))
    (call-with-lock (path-add-extension dir #".lock" #".") install-unless-present!))
  dir)
