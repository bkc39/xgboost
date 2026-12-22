#lang racket/base

(require (only-in ffi/unsafe _fun _int ffi-lib get-ffi-obj)
         (only-in racket/match match)
         (only-in "cuda-library.rkt" load-cuda-library warn-of-bad-device)
         (only-in "loader.rkt" dlopen)
         (only-in "native-location.rkt"
                  fetched
                  library-dir
                  library-file
                  missing-export-message
                  native-library-problem
                  shadowed-package-message
                  unloadable-message
                  wrong-abi-message))

(provide abi-version
         libstdc++-fallback
         load-native-library
         missing-export
         staged-library-problems)

;; XGB_ABI_VERSION in cpp/include/xgbcompat/c_api/global.h.
(define abi-version 1)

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

(define (open-library location)
  (with-handlers ([exn:fail? (lambda (e) (unloadable-message location (exn-message e)))])
    (define dir (library-dir location))
    (load-libstdc++-fallback! dir)
    (match location
      [(fetched cuda-dir _) (load-cuda-library cuda-dir)]
      [_ (void)])
    (ffi-lib (build-path dir library-file))))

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
   #rx"Racket from Nix.*LD_LIBRARY_PATH"
   (unloadable-message location "libstdc++.so.6: cannot open shared object file: No such file")))
