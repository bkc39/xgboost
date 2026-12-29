#lang racket/base

;; A machine to install the CUDA library on: a server with a wheel, a native
;; package, an addon directory and an NVIDIA driver, all of them false.

(require (only-in file/sha1 bytes->hex-string)
         (only-in file/zip zip)
         (only-in openssl ports->ssl-ports ssl-make-server-context)
         (only-in racket/file delete-directory/files file->bytes make-directory*)
         (only-in racket/match match-define)
         (only-in racket/path path-only)
         (only-in racket/port with-output-to-string)
         (only-in racket/tcp tcp-accept tcp-addresses tcp-listen)
         (only-in "../private/cuda-library.rkt" cuda-dir current-cuda-roots current-driver-version)
         (only-in "../private/cuda-setup.rkt" current-glibc current-gpu-control current-probe)
         (only-in "../private/cuda-wheel.rkt" cuda-wheel current-cuda-wheels wheel-member)
         (only-in "../private/custodian.rkt" call-with-custodian)
         (only-in "../private/native-location.rkt" current-native-platform library-file)
         (only-in "fixtures.rkt" call-with-temporary-directory put! write-program!))

(provide answer
         call-with-machine
         contents
         cuda12
         cuda12-dir
         cuda13
         cuda13-dir
         fixture-wheels
         library-path
         machine-package
         said
         stall-after
         wheel-bytes
         write-info!)

(define library-path "xgboost/lib/libxgboost.so")
(define contents `((,library-path "a CUDA library") ("xgboost.libs/libgomp.so" "gomp")))

(define (sha256 bytes)
  (bytes->hex-string (sha256-bytes bytes)))

;; It also holds an unpinned member that climbs out of its directory.
(define wheel-bytes
  (call-with-temporary-directory (lambda (dir)
                                   (define file (build-path dir "wheel.zip"))
                                   (parameterize ([current-directory dir])
                                     (for ([member (in-list (cons '("xx/evil" "evil") contents))])
                                       (match-define (list path text) member)
                                       (put! text path))
                                     (zip file "xx" "xgboost" "xgboost.libs"))
                                   (regexp-replace* #rx#"xx/evil" (file->bytes file) #"../evil"))))

;; Both hold the same files.
(define (fixture-wheels url)
  (define members
    (for/list ([member (in-list contents)])
      (match-define (list path text) member)
      (define bytes (string->bytes/utf-8 text))
      (wheel-member path (sha256 bytes) (bytes-length bytes))))
  (for/list ([cuda (in-list '(12 13))]
             [driver (in-list '("525" "580"))]
             [oldest-gpu (in-list '(70 75))])
    (cuda-wheel "3.5.0"
                cuda
                driver
                oldest-gpu
                (format "~a?cuda=~a" url cuda)
                (sha256 wheel-bytes)
                (bytes-length wheel-bytes)
                members)))

(define (cuda12)
  (match-define (list wheel _) (current-cuda-wheels))
  wheel)

(define (cuda13)
  (match-define (list _ wheel) (current-cuda-wheels))
  wheel)

(define (cuda12-dir root)
  (cuda-dir root (cuda12)))

(define (cuda13-dir root)
  (cuda-dir root (cuda13)))

(define ((answer bytes [status "200 OK"]) out)
  (fprintf out "HTTP/1.0 ~a\r\n\r\n" status)
  (write-bytes bytes out))

(define ((stall-after bytes) out)
  ((answer bytes) out)
  (flush-output out)
  (sync never-evt))

(define self-signed (collection-file-path "test.pem" "openssl"))

(define (accept-tls in out)
  (ports->ssl-ports in
                    out
                    #:mode 'accept
                    #:context (ssl-make-server-context 'auto
                                                       #:private-key (list 'pem self-signed)
                                                       #:certificate-chain self-signed)
                    #:close-original? #t))

(define (call-with-server scheme respond proc)
  (define requests (box 0))
  (define (answer-request in out)
    (let skip ()
      (unless (member (read-line in 'return-linefeed) (list "" eof))
        (skip)))
    (set-box! requests (add1 (unbox requests)))
    (respond out)
    (close-output-port out))
  (define (answer-tls in out)
    (with-handlers ([exn:fail? void])
      (call-with-values (lambda () (accept-tls in out)) answer-request)))
  (call-with-custodian
   (lambda ()
     (define listener (tcp-listen 0 16 #t "127.0.0.1"))
     (define-values (_host port _peer _peer-port) (tcp-addresses listener #t))
     (define (serve)
       (define-values (in out) (tcp-accept listener))
       (thread (lambda () ((if (equal? scheme "https") answer-tls answer-request) in out)))
       (serve))
     (thread serve)
     (proc (format "~a://127.0.0.1:~a/wheel.whl" scheme port) (lambda () (unbox requests))))))

(define (write-info! dir . body)
  (apply write-program! (build-path dir "info.rkt") body #:language 'setup/infotab))

(define (machine-package root)
  (build-path (path-only root) "collects" "xgboost-x86_64-linux"))

(define (write-package! package xgboost-version) ;; noqa
  (write-program! (build-path package "main.rkt")
                  '(provide native-libs-dir) ;; noqa
                  `(define native-libs-dir ,(path->string (build-path package "native-libs")))) ;; noqa
  (write-info! package '(define version "7.7") `(define xgboost-version ,xgboost-version)) ;; noqa
  (put! "shim" (build-path package "native-libs" library-file)))

(define (call-with-machine proc
                           #:scheme [scheme "http"]
                           #:respond [respond (answer wheel-bytes)]
                           #:probe [probe (lambda () '(driver 13020 (86)))]
                           #:environment [environment '()]
                           #:xgboost-version [xgboost-version "3.5.0"])
  (define environment-variables (environment-variables-copy (current-environment-variables)))
  (for ([name (in-list '(#"PLT_PKG_BUILD_SERVICE" #"NIX_BUILD_TOP"
                                                  #"IN_NIX_SHELL"
                                                  #"XGBOOST_NATIVE_LIB_PATH"
                                                  #"CUDA_VISIBLE_DEVICES"))])
    (environment-variables-set! environment-variables name #f))
  (call-with-temporary-directory
   (lambda (dir)
     (define root (build-path dir "addon"))
     (make-directory* root)
     (write-package! (machine-package root) xgboost-version)
     (parameterize ([current-environment-variables environment-variables]
                    [current-library-collection-paths (cons (build-path dir "collects")
                                                            (current-library-collection-paths))]
                    [current-native-platform "x86_64-linux"]
                    [current-cuda-roots (list root)]
                    [current-glibc (lambda () "2.31")]
                    [current-gpu-control (build-path dir "nvidiactl")]
                    [current-probe probe]
                    [current-driver-version (lambda () 13020)])
       (for ([variable (in-list (cons '("XGBOOST_DEVICE" "") environment))])
         (apply putenv variable))
       (call-with-server scheme
                         respond
                         (lambda (url requests)
                           (parameterize ([current-cuda-wheels (fixture-wheels url)])
                             (proc root requests))))))))

(define (said thunk)
  (define err (open-output-string))
  (define out
    (with-output-to-string (lambda ()
                             (parameterize ([current-error-port err])
                               (thunk)))))
  (values out (get-output-string err)))
