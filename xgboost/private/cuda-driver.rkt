#lang racket/base

;; Run as a program, writes what the NVIDIA driver says of itself:
;; none, (driver CUDA-VERSION DEVICE-COUNT) or (error CODE).

(require (only-in ffi/unsafe _fun _int _ptr _uint ->)
         (only-in racket/match match)
         (only-in "loader.rkt" dlopen dlsym))

(provide load-driver)

;; Where a loader that does not read /etc/ld.so.cache, as Nix's, has to be told
;; to look.
(define driver-directories
  (list "/run/opengl-driver/lib"
        "/usr/lib/wsl/lib"
        "/usr/lib/x86_64-linux-gnu"
        "/usr/lib64"
        "/usr/lib"))

(define (load-driver-from dir)
  (define file (build-path dir "libcuda.so.1"))
  (cond
    [(file-exists? file)
     ;; WSL's libcuda opens this by name.
     (dlopen (build-path dir "libdxcore.so"))
     (dlopen file)]
    [else #f]))

;; XGBoost opens libcuda.so.1 by name, and finds one loaded here by path.
(define (load-driver)
  (or (dlopen "libcuda.so.1") (ormap load-driver-from driver-directories)))

(define (driver-state driver)
  (define init (dlsym driver "cuInit" (_fun _uint -> _int)))
  (define (query name)
    (dlsym driver name (_fun (value : (_ptr o _int)) -> (code : _int) -> (and (zero? code) value))))
  (match (init 0)
    [0 (list 'driver ((query "cuDriverGetVersion")) ((query "cuDeviceGetCount")))]
    [code (list 'error code)]))

(module+ main
  (write (match (load-driver)
           [#f 'none]
           [driver (driver-state driver)])))
