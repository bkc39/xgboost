#lang racket/base

;; The CUDA libraries that are installed, and the one that a program loads.

(require (only-in ffi/unsafe ffi-lib)
         (only-in racket/match match)
         (only-in setup/dirs find-share-dir)
         (only-in "cuda-driver.rkt" driver-version load-driver)
         (only-in "cuda-wheel.rkt"
                  cuda-wheel-cuda
                  cuda-wheel-driver
                  cuda-wheel-members
                  cuda-wheel-name
                  cuda-wheel-version
                  cuda-wheel?
                  current-cuda-wheels
                  runs-with?
                  version->string
                  wheel-member-path
                  wheel-member-size)
         (only-in "native-platform.rkt" current-native-platform))

(provide (struct-out cuda-copy)
         bad-device-message
         cuda-copies
         cuda-dir
         cuda-directory
         cuda-platform?
         cuda-root
         current-cuda-roots
         current-driver-version
         device-setting
         fetch-command
         load-cuda-library
         locate-cuda-library
         one-line
         right-size?
         runnable-copy
         unused-cuda-message
         warn-of-bad-device)

(struct cuda-copy (wheel dir) #:transparent)

(define fetch-command "racket -l- xgboost/fetch-cuda")

(define (cuda-root user-specific?)
  (if user-specific?
      (find-system-path 'addon-dir)
      (find-share-dir)))

(define current-cuda-roots
  (make-parameter (filter values (list (cuda-root #t) (cuda-root #f)))))

;; The version of CUDA that the driver supports, or #f.
(define current-driver-version (make-parameter driver-version))

(define (cuda-directory root)
  (build-path root "xgboost-cuda"))

(define (cuda-dir root wheel)
  (simplify-path (build-path (cuda-directory root)
                             (format "~a-~a" (cuda-wheel-version wheel) (cuda-wheel-name wheel)))))

(define (cuda-copies roots wheels member-ok?)
  (for*/list ([wheel (in-list wheels)]
              [root (in-list roots)]
              #:do [(define dir (cuda-dir root wheel))]
              #:when (for/and ([member (in-list (cuda-wheel-members wheel))])
                       (define file (build-path dir (wheel-member-path member)))
                       (and (file-exists? file) (member-ok? file member))))
    (cuda-copy wheel dir)))

;; The older CUDA's, if there are two: setup adds it where a GPU needs it, and the
;; driver's version does not tell of the GPUs.
(define (runnable-copy copies version)
  (for/first ([copy (in-list copies)]
              #:when (runs-with? (cuda-copy-wheel copy) version))
    copy))

(define (right-size? file member)
  (= (file-size file) (wheel-member-size member)))

(define (cuda-platform?)
  (equal? (current-native-platform) "x86_64-linux"))

;; -> auto, cpu, cuda, invalid, or the wheel it names
(define (device-setting)
  (match (getenv "XGBOOST_DEVICE")
    [(or #f "") 'auto]
    ["cpu" 'cpu]
    ["cuda" 'cuda]
    [name
     (or (for/first ([wheel (in-list (current-cuda-wheels))]
                     #:when (equal? (cuda-wheel-name wheel) name))
           wheel)
         'invalid)]))

(define (bad-device-message)
  (format "XGBOOST_DEVICE is ~s, but it can only be \"cpu\", \"cuda\", \"cuda12\" or \"cuda13\""
          (getenv "XGBOOST_DEVICE")))

(define (one-line message)
  (regexp-replace* #px"\\s*\n\\s*" message "; "))

(define (wheels-to-load)
  (match (device-setting)
    ['cpu '()]
    [(? cuda-wheel? wheel) (list wheel)]
    [_ (current-cuda-wheels)]))

(define (installed-copies wheels)
  (if (cuda-platform?)
      (cuda-copies (current-cuda-roots) wheels right-size?)
      '()))

(define (locate-cuda-library [wheels (wheels-to-load)])
  (match (installed-copies wheels)
    ['() #f]
    [copies
     (define copy (runnable-copy copies ((current-driver-version))))
     (and copy (cuda-copy-dir copy))]))

(define (old-driver-message wheel version)
  (define remedy
    (if (and (not (cuda-wheel? (device-setting))) (runs-with? (car (current-cuda-wheels)) version))
        (format "run `~a` for one that fits" fetch-command)
        "update the driver"))
  (format (string-append "the CUDA ~a one needs NVIDIA driver ~a or later, but this driver supports "
                         "CUDA ~a: ~a, or set XGBOOST_DEVICE=cpu")
          (cuda-wheel-cuda wheel)
          (cuda-wheel-driver wheel)
          (version->string version)
          remedy))

;; -> why none is loaded though one is installed or asked for, or #f
(define (unused-cuda-message)
  (define setting (device-setting))
  (match (installed-copies (wheels-to-load))
    ['()
     (and (cuda-platform?)
          (cuda-wheel? setting)
          (format "XGBOOST_DEVICE is ~s, but that library is not installed: run `XGBOOST_DEVICE=~a ~a`"
                  (cuda-wheel-name setting)
                  (cuda-wheel-name setting)
                  fetch-command))]
    [copies
     (define version ((current-driver-version)))
     (and (not (runnable-copy copies version))
          (old-driver-message (cuda-copy-wheel (car copies)) version))]))

(define (warn-of-bad-device)
  (when (eq? (device-setting) 'invalid)
    (eprintf "xgboost: ~a; ignoring it\n" (bad-device-message))))

;; -> whether it is loaded. The libxgboost of the package then gives way to it.
(define (load-cuda-library dir)
  (load-driver)
  (with-handlers ([exn:fail? (lambda (e)
                               (eprintf (string-append "xgboost: using the CPU library, because the CUDA one "
                                                       "would not load: ~a; if its files are damaged, `~a` "
                                                       "replaces them; XGBOOST_DEVICE=cpu keeps it from "
                                                       "being tried\n")
                                        (one-line (exn-message e))
                                        fetch-command)
                               #f)])
    (and (ffi-lib (build-path dir "xgboost" "lib" "libxgboost.so")) #t)))
