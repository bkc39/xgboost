#lang racket/base

;; Native library handle and FFI definer shared by every raw module.

(require (for-syntax racket/base
                     (only-in "../../private/native-location.rkt" native-package-modules))
         (only-in ffi/unsafe _float make-ctype)
         (only-in ffi/unsafe/define define-ffi-definer)
         (only-in racket/path path-only)
         racket/runtime-path
         (only-in "../../private/native-library.rkt" load-native-library missing-export)
         (only-in "../../private/native-location.rkt" locate-native-library native-package-modules))

(provide _real
         define-xgb)

(define-runtime-path staged-dir "../../native-libs")
(define-runtime-path xgboost-info "../../info.rkt")

;; `raco exe` and `raco distribute` carry what the compile-time value names, so
;; it must resolve; at run time the same name finds the carried copy.
(define-runtime-path-list package-modules
                          #:runtime?-id runtime?
                          (native-package-modules #:installed? (not runtime?)))

(define location (locate-native-library staged-dir package-modules))

(define-ffi-definer define-xgb
                    (load-native-library location (path-only xgboost-info))
                    #:default-make-fail (missing-export location))

;; `_float` takes flonums only.
(define _real
  (make-ctype _float real->double-flonum #f))
