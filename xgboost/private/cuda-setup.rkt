#lang racket/base

(require (only-in compiler/find-exe find-exe)
         (only-in ffi/unsafe _fun _string -> get-ffi-obj)
         (only-in racket/match == match)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in "cuda-fetch.rkt" fetch-cuda-library intact-cuda-dir)
         (only-in "cuda-library.rkt"
                  bad-device-message
                  cuda-platform?
                  cuda-root
                  current-cuda-roots
                  device-setting
                  fetch-command
                  one-line)
         (only-in "custodian.rkt" call-with-custodian)
         (only-in "native-location.rkt" cuda-mismatch current-native-platform package-location))

(provide current-glibc
         current-gpu-control
         current-probe
         fetch-cuda!
         probe-driver
         probe-timeout
         setup-cuda!)

(define-runtime-path driver-program "cuda-driver.rkt")

(define probe-timeout (make-parameter 20))

(define (read-state out)
  (with-handlers ([exn:fail:read? (lambda (_) 'crashed)])
    (match (read out)
      [(? eof-object?) 'crashed]
      [state state])))

;; In a process of its own, since a broken driver can hang or crash.
(define (probe-driver #:program [program driver-program])
  (call-with-custodian
   (lambda ()
     (define discard (open-output-file "/dev/null" #:exists 'append))
     (define-values (process out in _err)
       (parameterize ([current-subprocess-custodian-mode 'kill])
         (subprocess #f #f discard (find-exe) program)))
     (close-output-port in)
     (define answer (make-channel))
     (thread (lambda ()
               (sync process)
               (channel-put answer (read-state out))))
     (or (sync/timeout (probe-timeout) answer) 'timeout))))

(define current-probe (make-parameter probe-driver))

;; CUDA 12.x runs on any driver of CUDA 12.0 or later, 525.60.13, by NVIDIA's
;; minor version compatibility, and the wheel holds code for every GPU such a
;; driver knows.
(define oldest-driver 12000)

(define (cuda-version->string version)
  (format "~a.~a" (quotient version 1000) (quotient (remainder version 1000) 10)))

(define no-device 100)
(define stub-library 34)
(define driver-mismatch 803)

(define current-gpu-control (make-parameter "/dev/nvidiactl"))

(define (closed-gpu)
  (define control (current-gpu-control))
  (and (not (equal? (getenv "CUDA_VISIBLE_DEVICES") ""))
       (file-exists? control)
       (with-handlers ([exn:fail:filesystem?
                        (lambda (_) (format "this user cannot open the NVIDIA GPU (~a): get access to it" control))])
         (define-values (in out) (open-input-output-file control #:exists 'update))
         (close-input-port in)
         (close-output-port out)
         #f)))

(define (usable-gpu)
  (match ((current-probe))
    [(or 'none (list 'driver _ 0) (list 'error (== no-device)) (list 'error (== stub-library)))
     (closed-gpu)]
    [(list 'driver (? number? version) (? number?))
     (or (>= version oldest-driver)
         (format (string-append "the NVIDIA driver supports CUDA ~a, but the library needs CUDA ~a "
                                "(525.60.13) or later: update the driver")
                 (cuda-version->string version)
                 (cuda-version->string oldest-driver)))]
    [(list 'error (== driver-mismatch))
     "the NVIDIA driver was updated, and the old one still runs (error 803): reboot"]
    [(list 'error code)
     (format "the NVIDIA driver answered with error ~a: see that `nvidia-smi` works" code)]
    ['timeout
     (format "the NVIDIA driver did not answer within ~a s: see that `nvidia-smi` works" (probe-timeout))]
    [_ "asking the NVIDIA driver for its GPUs failed: see that `nvidia-smi` works"]))

(define (glibc-version)
  (define query (get-ffi-obj "gnu_get_libc_version" #f (_fun -> _string) (lambda () #f)))
  (and query (query)))

(define current-glibc (make-parameter glibc-version))

(define (glibc-problem)
  (match ((current-glibc))
    [(regexp #px"^2[.](\\d+)" (list _ (app string->number minor)))
     #:when (>= minor 27)
     #f]
    [found
     (format (string-append "it needs glibc 2.27 or later, but this system has ~a; "
                            "XGBOOST_DEVICE=cpu keeps the install from trying")
             (or found "another libc"))]))

(define (report! reason)
  (eprintf "xgboost: installed no CUDA library: ~a\n" (one-line reason))
  #f)

(define (report-failure! e)
  (report! (format "~a; to try again, run `~a`" (exn-message e) fetch-command)))

(define (fetch-now! root)
  (cond
    [(not (cuda-platform?))
     (report! (format "there is none for ~a, only for x86_64-linux" (current-native-platform)))]
    [(or (glibc-problem) (cuda-mismatch (package-location))) => report!]
    [else
     (with-handlers ([exn:fail? report-failure!])
       (fetch-cuda-library root))]))

(define (fetch-cuda! #:root [root (cuda-root #t)])
  (define dir (fetch-now! root))
  (when dir
    (printf "xgboost: the CUDA library is in ~a\n" dir)
    (when (eq? (device-setting) 'cpu)
      (displayln "xgboost: it is not used while XGBOOST_DEVICE is \"cpu\"")))
  dir)

(define (hermetic-build?)
  (or (getenv "PLT_PKG_BUILD_SERVICE")
      (and (getenv "NIX_BUILD_TOP") (not (getenv "IN_NIX_SHELL")))))

(define (install-if-wanted! root roots)
  (define (missing?)
    (and (cuda-platform?) (not (intact-cuda-dir roots))))
  (match (device-setting)
    ['invalid
     #:when (missing?)
     (report! (format "~a; to get it, run `~a`" (bad-device-message) fetch-command))]
    ['cuda
     #:when (or (not (cuda-platform?)) (missing?))
     (fetch-now! root)]
    ['auto
     #:when (missing?)
     (match (usable-gpu)
       [#f (void)]
       [#t (fetch-now! root)]
       [problem (report! (format "~a, then run `~a`" problem fetch-command))])]
    [_ (void)]))

(define (setup-cuda! user-specific? #:root [root (cuda-root user-specific?)])
  (unless (hermetic-build?)
    (with-handlers ([exn:fail? report-failure!])
      (install-if-wanted! root
                          (if user-specific?
                              (current-cuda-roots)
                              (list root))))
    (void)))
