#lang racket/base

(require (only-in ffi/unsafe ffi-lib)
         (only-in racket/match match)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in setup/dirs find-share-dir)
         (only-in "cuda-driver.rkt" load-driver)
         (only-in "native-platform.rkt" current-native-platform))

(provide (struct-out cuda-wheel)
         (struct-out wheel-member)
         bad-device-message
         cuda-dir
         cuda-platform?
         cuda-root
         current-cuda-roots
         current-cuda-wheel
         device-setting
         fetch-command
         find-cuda-dir
         load-cuda-library
         locate-cuda-library
         one-line
         right-size?
         warn-of-bad-device)

(struct cuda-wheel (version url sha256 size members) #:transparent)

(struct wheel-member (path sha256 size) #:transparent)

(define-runtime-path cuda-wheel-pin "cuda-wheel.rktd")

(define fetch-command "racket -l- xgboost/fetch-cuda")

(define (read-cuda-wheel path)
  (match (call-with-input-file* path read)
    [(list (list 'version version)
           (list 'url url)
           (list 'sha256 sha256)
           (list 'size size)
           (list 'members (list paths (list 'sha256 sha256s) (list 'size sizes)) ...)) ;; noqa
     (cuda-wheel version url sha256 size (map wheel-member paths sha256s sizes))]))

(define current-cuda-wheel (make-parameter (read-cuda-wheel cuda-wheel-pin)))

(define (cuda-root user-specific?)
  (if user-specific?
      (find-system-path 'addon-dir)
      (find-share-dir)))

(define current-cuda-roots
  (make-parameter (filter values (list (cuda-root #t) (cuda-root #f)))))

(define (cuda-dir root)
  (simplify-path (build-path root "xgboost-cuda" (cuda-wheel-version (current-cuda-wheel)))))

(define (find-cuda-dir roots member-ok?)
  (for/first ([root (in-list roots)]
              #:do [(define dir (cuda-dir root))]
              #:when (for/and ([member (in-list (cuda-wheel-members (current-cuda-wheel)))])
                       (define file (build-path dir (wheel-member-path member)))
                       (and (file-exists? file) (member-ok? file member))))
    dir))

(define (right-size? file member)
  (= (file-size file) (wheel-member-size member)))

(define (cuda-platform?)
  (equal? (current-native-platform) "x86_64-linux"))

(define (device-setting)
  (match (getenv "XGBOOST_DEVICE")
    [(or #f "") 'auto]
    ["cpu" 'cpu]
    ["cuda" 'cuda]
    [_ 'invalid]))

(define (bad-device-message)
  (format "XGBOOST_DEVICE is ~s, but it can only be \"cpu\" or \"cuda\"" (getenv "XGBOOST_DEVICE")))

(define (one-line message)
  (regexp-replace* #px"\\s*\n\\s*" message "; "))

(define (locate-cuda-library)
  (and (cuda-platform?)
       (not (eq? (device-setting) 'cpu))
       (find-cuda-dir (current-cuda-roots) right-size?)))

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
