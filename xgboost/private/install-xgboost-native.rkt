#lang racket/base

(require (only-in racket/file copy-directory/files delete-directory/files make-directory*)
         (only-in racket/match match)
         (only-in "cuda-library.rkt" current-driver-version)
         (only-in "cuda-setup.rkt" no-driver setup-cuda!)
         (only-in "native-library.rkt" staged-library-problems)
         (only-in "native-location.rkt"
                  fetched?
                  locate-native-library
                  missing?
                  native-library-problem
                  override
                  packaged?
                  staged?))

(provide pre-installer)

(define native-entry #px"^lib(xgbcompat|xgboost|gomp|stdc\\+\\+)\\.|^(xgboost(_cpu[.]libs)?|fallback)$")

(define (copy-native-libs! source-dir dest-dir)
  (for ([entry (in-list (directory-list source-dir))]
        #:when (regexp-match? native-entry (path->string entry)))
    (define dest (build-path dest-dir entry))
    (delete-directory/files dest #:must-exist? #f)
    (copy-directory/files (build-path source-dir entry) dest)))

(define (warn problem)
  (eprintf "xgboost: ~a\n" problem))

(define (install-native! this-collection-path user-specific?)
  (define native-libs-dir (build-path this-collection-path "native-libs"))
  ;; `raco distribute` copies it, even empty, and fails without it.
  (make-directory* native-libs-dir)
  (define location (locate-native-library native-libs-dir))
  (define problem (native-library-problem location this-collection-path))
  (match location
    [(? missing?) (warn problem)]
    [_
     #:when problem
     (error 'xgboost "~a" problem)]
    [(override dir) (copy-native-libs! dir native-libs-dir)]
    [(? staged?) (for-each warn (staged-library-problems location this-collection-path))]
    [(or (? packaged?) (? fetched?)) (setup-cuda! user-specific?)]
    [_ (void)]))

(define (pre-installer _collections-top-path this-collection-path user-specific?)
  (parameterize ([current-driver-version no-driver])
    (install-native! this-collection-path user-specific?)))
