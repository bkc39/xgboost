#lang racket/base

(require (only-in ffi/unsafe _fun _int ffi-lib get-ffi-obj)
         (only-in racket/match match)
         (only-in "cuda-library.rkt"
                  load-cuda-library
                  locate-cuda-library
                  unused-cuda-message
                  warn-of-bad-device)
         (only-in "loader.rkt" dlopen)
         (only-in "native-location.rkt"
                  cuda-mismatch
                  fetched
                  library-dir
                  library-file
                  missing-export-message
                  native-library-problem
                  packaged?
                  shadowed-package-message
                  unloadable-message
                  wrong-abi-message))

(provide abi-version
         libstdc++-fallback
         load-native-library
         missing-export
         staged-library-problems)

;; XGB_ABI_VERSION in cpp/include/xgbcompat/c_api/global.h.
(define abi-version 4)

(define (raise-native message)
  (error 'xgboost "~a" message))

(define (library-abi-version library)
  (define query (get-ffi-obj "xgb_abi_version" library (_fun -> _int) (lambda () #f)))
  (and query (query)))

(define (system-libstdc++?)
  (and (dlopen "libstdc++.so.6") #t))

(define (libstdc++-fallback dir #:system? [system? system-libstdc++?])
  (define bundled (build-path dir "fallback" "libstdc++.so.6"))
  (and (file-exists? bundled) (not (system?)) bundled))

;; Loaded by path, it satisfies every later library that needs a libstdc++.
(define (load-libstdc++-fallback! dir)
  (define bundled (libstdc++-fallback dir))
  (when bundled
    (dlopen bundled)))

(define (warn-of-mismatch location)
  (define mismatch (and (locate-cuda-library) (cuda-mismatch location)))
  (when mismatch
    (eprintf "xgboost: not using the CUDA library: ~a, or set XGBOOST_DEVICE=cpu\n" mismatch)))

(define (warn-of-unused location)
  (define reason (and (packaged? location) (unused-cuda-message)))
  (when reason
    (eprintf "xgboost: using the CPU library: ~a\n" reason)))

;; -> the location that is in use
(define (load-dependencies location)
  (load-libstdc++-fallback! (library-dir location))
  (warn-of-mismatch location)
  (warn-of-unused location)
  (match location
    [(fetched cuda-dir package)
     #:when (not (load-cuda-library cuda-dir))
     package]
    [_ location]))

(define (open-library location)
  (define used (load-dependencies location))
  (with-handlers ([exn:fail? (lambda (e) (unloadable-message used (exn-message e)))])
    (ffi-lib (build-path (library-dir used) library-file))))

(define (library-or-problem location xgboost-dir abi)
  (match (or (native-library-problem location xgboost-dir) (open-library location))
    [(? string? problem) problem]
    [library
     (define found (library-abi-version library))
     (if (eqv? found abi)
         library
         (wrong-abi-message location found abi))]))

(define (load-native-library location xgboost-dir #:abi [abi abi-version])
  (warn-of-bad-device)
  (match (library-or-problem location xgboost-dir abi)
    [(? string? problem) (raise-native problem)]
    [library library]))

(define (staged-library-problems location xgboost-dir #:abi [abi abi-version])
  (filter string?
          (list (shadowed-package-message location)
                (library-or-problem location xgboost-dir abi))))

(define ((missing-export location) name)
  (lambda () (raise-native (missing-export-message location name))))

(module+ test
  (require (only-in rackunit check-false check-regexp-match)
           (only-in "native-location.rkt" staged))
  (define location (staged (string->path "/libs")))
  (check-false (library-abi-version (ffi-lib #f)))
  (check-regexp-match #rx"has no ABI version, but this xgboost needs ABI version 1"
                      (wrong-abi-message location #f 1))
  (check-regexp-match #rx"lacks the export for xgb_new.*/libs"
                      (missing-export-message location 'xgb_new))
  (check-regexp-match
   #rx"LD_LIBRARY_PATH.*, or put one in /libs/fallback$"
   (unloadable-message location "libstdc++.so.6: cannot open shared object file: No such file")))
