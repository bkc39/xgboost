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
         (only-in "native-platform.rkt" current-native-platform))

(provide current-probe
         current-glibc
         fetch-now!
         probe-driver
         probe-timeout
         setup-cuda!)

(define-runtime-path driver-program "cuda-driver.rkt")

(define probe-timeout (make-parameter 20))

;; In a process of its own, since a broken driver can hang or crash.
(define (probe-driver #:program [program driver-program])
  (call-with-custodian
   (lambda ()
     (define discard (open-output-file "/dev/null" #:exists 'append))
     (define-values (process out in _err)
       (parameterize ([current-subprocess-custodian-mode 'kill])
         (subprocess #f #f discard (find-exe) program)))
     (close-output-port in)
     (if (sync/timeout (probe-timeout) process)
         (with-handlers ([exn:fail:read? (lambda (_) 'crashed)])
           (match (read out)
             [(? eof-object?) 'crashed]
             [state state]))
         'timeout))))

(define current-probe (make-parameter probe-driver))

;; CUDA 12.x runs on any driver of CUDA 12.0 or later, 525.60.13, by NVIDIA's
;; minor version compatibility, and the wheel holds code for every GPU such a
;; driver knows.
(define oldest-driver 12000)

(define (cuda-version->string version)
  (format "~a.~a" (quotient version 1000) (quotient (remainder version 1000) 10)))

(define no-device 100)
(define stub-library 34)

;; -> #t, #f or why the GPU cannot be used
(define (usable-gpu)
  (match ((current-probe))
    [(or 'none (list 'driver _ 0) (list 'error (== no-device)) (list 'error (== stub-library))) #f]
    [(list 'driver (? number? version) _)
     #:when (< version oldest-driver)
     (format "the NVIDIA driver supports CUDA ~a, but the library needs a driver for CUDA ~a (525.60.13) or later"
             (cuda-version->string version)
             (cuda-version->string oldest-driver))]
    [(list 'driver _ _) #t]
    [(list 'error code) (format "the NVIDIA driver answered with error ~a" code)]
    ['timeout (format "the NVIDIA driver did not answer within ~a s" (probe-timeout))]
    [_ "asking the NVIDIA driver for its GPUs failed"]))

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
     (format "the library needs glibc 2.27 or later, but this system has ~a"
             (or found "another libc"))]))

(define (report! reason)
  (eprintf "xgboost: using the CPU library, because the CUDA one was not installed: ~a\n"
           (one-line reason)))

(define (report-retry! reason)
  (report! (format "~a; to try again, run `~a`" reason fetch-command)))

;; -> whether the library is installed
(define (fetch-now! root)
  (define (refuse say! reason)
    (say! reason)
    #f)
  (cond
    [(not (cuda-platform?))
     (refuse report!
             (format "there is none for ~a, only for x86_64-linux" (current-native-platform)))]
    [(glibc-problem) => (lambda (problem) (refuse report-retry! problem))]
    [else
     (with-handlers ([exn:fail? (lambda (e) (refuse report-retry! (exn-message e)))])
       (fetch-cuda-library root))]))

(define (hermetic-build?)
  (or (getenv "PLT_PKG_BUILD_SERVICE")
      (and (getenv "NIX_BUILD_TOP") (not (getenv "IN_NIX_SHELL")))))

(define (install-if-wanted! root roots)
  (define (missing?)
    (and (cuda-platform?) (not (intact-cuda-dir roots))))
  (match (device-setting)
    ['invalid
     (eprintf "xgboost: ~a; installed no CUDA library; to get it, run `~a`\n"
              (bad-device-message)
              fetch-command)]
    ['cuda
     #:when (or (not (cuda-platform?)) (missing?))
     (fetch-now! root)]
    ['auto
     #:when (missing?)
     (match (usable-gpu)
       [#f (void)]
       [#t (fetch-now! root)]
       [problem (report-retry! problem)])]
    [_ (void)]))

(define (setup-cuda! user-specific? #:root [root (cuda-root user-specific?)])
  (unless (hermetic-build?)
    (with-handlers ([exn:fail? (lambda (e) (report-retry! (exn-message e)))])
      (install-if-wanted! root
                          (if user-specific?
                              (current-cuda-roots)
                              (list root))))
    (void)))
