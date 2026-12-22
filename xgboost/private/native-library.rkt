#lang racket/base

(require (only-in ffi/unsafe _fun _int ffi-lib get-ffi-obj)
         (only-in "native-location.rkt"
                  library-file
                  missing-export-message
                  native-library-problem
                  native-location-dir
                  unloadable-message
                  wrong-abi-message))

(provide abi-version
         load-native-library
         missing-export)

;; XGB_ABI_VERSION in cpp/include/xgbcompat/c_api/global.h.
(define abi-version 1)

(define (raise-native message)
  (error 'xgboost "~a" message))

(define (library-abi-version library)
  (define query (get-ffi-obj "xgb_abi_version" library (_fun -> _int) (lambda () #f)))
  (and query (query)))

(define (load-native-library location wanted #:abi [abi abi-version])
  (define problem (native-library-problem location wanted))
  (when problem
    (raise-native problem))
  (define library
    (with-handlers ([exn:fail? (lambda (e)
                                 (raise-native (unloadable-message location (exn-message e))))])
      (ffi-lib (build-path (native-location-dir location) library-file))))
  (define found (library-abi-version library))
  (unless (eqv? found abi)
    (raise-native (wrong-abi-message location found abi)))
  library)

(define ((missing-export location) name)
  (lambda () (raise-native (missing-export-message location name))))

(module+ test
  (require (only-in rackunit check-false check-regexp-match)
           (only-in "native-location.rkt" native-location))
  (define staged (native-location 'staged (string->path "/libs") #f #f #f))
  (check-false (library-abi-version (ffi-lib #f)))
  (check-regexp-match #rx"has no ABI version, but this xgboost needs ABI version 1"
                      (wrong-abi-message staged #f 1))
  (check-regexp-match #rx"lacks the export for xgb_new.*/libs"
                      (missing-export-message staged 'xgb_new))
  (check-regexp-match
   #rx"Racket from Nix.*LD_LIBRARY_PATH"
   (unloadable-message staged "libstdc++.so.6: cannot open shared object file: No such file")))
