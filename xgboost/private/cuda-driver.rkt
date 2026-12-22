#lang racket/base

;; Run as a program, writes what the NVIDIA driver says of itself:
;; none, (driver CUDA-VERSION DEVICE-COUNT) or (error CODE).

(require (only-in ffi/unsafe _fun _int _ptr _uint -> ffi-lib get-ffi-obj)
         (only-in racket/match match))

(provide driver-directories
         load-driver)

;; Where a loader that does not read /etc/ld.so.cache, as Nix's, has to be told
;; to look.
(define driver-directories
  (list "/run/opengl-driver/lib"
        "/usr/lib/wsl/lib"
        "/usr/lib/x86_64-linux-gnu"
        "/usr/lib64"
        "/usr/lib"))

(define (try-load path [version #f])
  (ffi-lib path version #:fail (lambda () #f)))

(define (load-driver-from dir)
  (define file (build-path dir "libcuda.so.1"))
  (cond
    [(file-exists? file)
     ;; WSL's libcuda opens this by name.
     (try-load (build-path dir "libdxcore.so"))
     (try-load file)]
    [else #f]))

;; XGBoost opens libcuda.so.1 by name, and finds one loaded here by path.
(define (load-driver [directories driver-directories])
  (or (try-load "libcuda" '("1")) (ormap load-driver-from directories)))

(define (driver-state driver)
  (define init (get-ffi-obj "cuInit" driver (_fun _uint -> _int)))
  (define (query name)
    (get-ffi-obj name driver (_fun (value : (_ptr o _int)) -> (code : _int) -> (and (zero? code) value))))
  (match (init 0)
    [0 (list 'driver ((query "cuDriverGetVersion")) ((query "cuDeviceGetCount")))]
    [code (list 'error code)]))

(module+ main
  (write (match (load-driver)
           [#f 'none]
           [driver (driver-state driver)])))
