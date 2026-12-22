#lang racket/base

(require (only-in racket/file copy-directory/files delete-directory/files make-directory*)
         (only-in racket/match match)
         (only-in "native-location.rkt"
                  locate-native-library
                  manifest-problem
                  native-library-problem
                  native-location
                  required-native-version))

(provide pre-installer)

;; The libraries themselves, and the two directories of a release build.
(define native-entry #px"^lib(xgbcompat|xgboost|gomp|omp|stdc\\+\\+)\\.|^xgboost([.]libs)?$")

(define (copy-native-libs! source-dir dest-dir)
  (make-directory* dest-dir)
  (for ([entry (in-list (directory-list source-dir))]
        #:when (regexp-match? native-entry (path->string entry)))
    (define dest (build-path dest-dir entry))
    (delete-directory/files dest #:must-exist? #f)
    (copy-directory/files (build-path source-dir entry) dest)))

(define (pre-installer _collections-top-path this-collection-path _user-specific?)
  (define native-libs-dir (build-path this-collection-path "native-libs"))
  (define location (locate-native-library native-libs-dir))
  (define problem
    (or (native-library-problem location (required-native-version this-collection-path))
        (match location
          [(native-location 'package _ _ _ _) (manifest-problem location)]
          [_ #f])))
  (match location
    [(native-location 'missing _ _ _ _) (eprintf "xgboost: ~a\n" problem)]
    [_
     #:when problem
     (error 'xgboost "~a" problem)]
    [(native-location 'override dir _ _ _) (copy-native-libs! dir native-libs-dir)]
    [_ (void)]))
