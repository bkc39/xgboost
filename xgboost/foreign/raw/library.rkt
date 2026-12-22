#lang racket/base

;; Native library handle and FFI definer shared by every raw module.

(require (only-in ffi/unsafe/define define-ffi-definer)
         (only-in racket/path path-only)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in "../../private/native-library.rkt" load-native-library missing-export)
         (only-in "../../private/native-location.rkt"
                  locate-native-library
                  required-native-version))

(provide define-xgb)

(define-runtime-path staged-dir "../../native-libs")
(define-runtime-path xgboost-info "../../info.rkt")

(define location (locate-native-library staged-dir))

(define-ffi-definer define-xgb
                    (load-native-library location (required-native-version (path-only xgboost-info)))
                    #:default-make-fail (missing-export location))
