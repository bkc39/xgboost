#lang racket/base

;; Run as a program, writes what the NVIDIA driver says of itself:
;; none, (driver CUDA-VERSION (GPU ...)) or (error CODE CUDA-VERSION). A GPU is ten times its
;; compute capability. #f stands for what it did not say.

(require (only-in ffi/unsafe _fun _int _ptr _uint ->)
         (only-in racket/match match)
         syntax/parse/define
         (only-in "loader.rkt" dlopen dlsym))

(provide driver-version
         load-driver)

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

(define-syntax-parse-rule (query driver:expr name:expr input-type:expr ...) ;; noqa
  (dlsym driver
         name
         (_fun (value : (_ptr o _int)) input-type ... -> (code : _int) -> (and (zero? code) value))))

;; Without cuInit, it starts no GPU and opens no device. -> #f without a driver
(define (driver-version)
  (define driver (load-driver))
  (and driver ((query driver "cuDriverGetVersion"))))

(define capability-major 75)
(define capability-minor 76)

(define (gpu-capability driver number)
  (define gpu ((query driver "cuDeviceGet" _int) number))
  (define attribute (query driver "cuDeviceGetAttribute" _int _int))
  (define major (and gpu (attribute capability-major gpu)))
  (define minor (and gpu (attribute capability-minor gpu)))
  (and major minor (+ (* 10 major) minor)))

(define (driver-state driver)
  (define init (dlsym driver "cuInit" (_fun _uint -> _int)))
  (define (version)
    ((query driver "cuDriverGetVersion")))
  (match (init 0)
    [0
     (define count ((query driver "cuDeviceGetCount")))
     (list 'driver
           (version)
           (and count
                (for/list ([number (in-range count)])
                  (gpu-capability driver number))))]
    [code (list 'error code (version))]))

(module+ main
  (write (match (load-driver)
           [#f 'none]
           [driver (driver-state driver)])))
