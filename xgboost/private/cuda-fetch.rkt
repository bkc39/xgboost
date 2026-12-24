#lang racket/base

(require (only-in file/unzip read-zip-directory unzip-entry)
         (only-in net/url get-pure-port/headers string->url url-host)
         (only-in net/url-connect current-https-protocol)
         (only-in racket/file
                  call-with-file-lock/timeout
                  delete-directory/files
                  make-directory*
                  make-parent-directory*)
         (only-in racket/match match)
         (only-in racket/path path-only)
         (only-in racket/port copy-port)
         (only-in "cuda-library.rkt"
                  cuda-dir
                  cuda-wheel-members
                  cuda-wheel-sha256
                  cuda-wheel-size
                  cuda-wheel-url
                  cuda-wheel-version
                  current-cuda-wheel
                  find-cuda-dir
                  right-size?
                  wheel-member-path
                  wheel-member-sha256)
         (only-in "custodian.rkt" call-with-custodian)
         (only-in "file-sha256.rkt" file-sha256))

(provide connect-timeout
         download-timeout
         fetch-cuda-library
         intact-cuda-dir
         read-timeout)

(define connect-timeout (make-parameter 30))

(define read-timeout (make-parameter 60))

;; 95 MB in it takes 27 kB/s.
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
(define (copy-wheel in out host)
  (define buffer (make-bytes 65536))
  (define deadline (alarm-evt (+ (current-inexact-milliseconds) (* 1000 (download-timeout)))))
  (let loop ([left (cuda-wheel-size (current-cuda-wheel))])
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

(define (download! url host file)
  (call-with-custodian
   (lambda ()
     (define in (open-wheel-in-time url host))
     (call-with-output-file* file (lambda (out) (copy-wheel in out host))))))

(define (check-download file host)
  (define wheel (current-cuda-wheel))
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

(define (unpack! file dir)
  (define directory (read-zip-directory file))
  (for ([member (in-list (cuda-wheel-members (current-cuda-wheel)))])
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

(define (install! dir)
  (define url (cuda-wheel-url (current-cuda-wheel)))
  (define host (url-host (string->url url)))
  (define part (path-add-extension dir #".part" #"."))
  (printf "xgboost: downloading the CUDA library of XGBoost ~a (~a MB) from ~a\n"
          (cuda-wheel-version (current-cuda-wheel))
          (round (/ (cuda-wheel-size (current-cuda-wheel)) 1000000))
          host)
  (flush-output)
  (call-with-part part
                  (lambda ()
                    (define file (build-path part "wheel.zip"))
                    (make-directory* part)
                    (download! url host file)
                    (check-download file host)
                    (unpack! file part)
                    (delete-file file)
                    (delete-directory/files dir #:must-exist? #f)
                    (rename-file-or-directory part dir)))
  (printf "xgboost: installed the CUDA library in ~a\n" dir))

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

(define (intact-cuda-dir roots)
  (find-cuda-dir roots
                 (lambda (file member)
                   (and (right-size? file member)
                        (equal? (file-sha256 file) (wheel-member-sha256 member))))))

(define (fetch-cuda-library root)
  (define dir (cuda-dir root))
  (define (present)
    (intact-cuda-dir (list root)))
  (define (install-unless-present!)
    (unless (present)
      (install! dir))
    dir)
  (cond
    [(present)]
    [else
     (make-directory* (path-only dir))
     (call-with-lock (path-add-extension dir #".lock" #".") install-unless-present!)]))
