#lang racket/base

(require (only-in racket/match == match)
         (only-in racket/path path-only)
         (only-in setup/getinfo get-info/full)
         (only-in threading ~>)
         (only-in version/utils valid-version? version<?)
         (only-in "cuda-library.rkt" cuda-wheel-version current-cuda-wheel locate-cuda-library)
         (only-in "native-platform.rkt" current-native-platform))

(provide (struct-out broken)
         (struct-out embedded)
         (struct-out fetched)
         (struct-out missing)
         (struct-out native-location)
         (struct-out override)
         (struct-out packaged)
         (struct-out staged)
         cuda-mismatch
         current-native-platform ;; noqa
         library-dir
         library-file
         locate-native-library
         missing-export-message
         native-library-problem
         native-package
         native-package-modules
         package-location
         shadowed-package-message
         wrong-abi-message
         unloadable-message)

(struct native-location (dir) #:transparent)
(struct override native-location () #:transparent)
(struct staged native-location () #:transparent)
(struct packaged native-location (root version xgboost-version) #:transparent)
(struct fetched native-location (package) #:transparent)
(struct embedded native-location () #:transparent)
(struct broken native-location (cause) #:transparent)
(struct missing native-location () #:transparent)

(define override-variable "XGBOOST_NATIVE_LIB_PATH")

(define native-platforms '("x86_64-linux" "aarch64-linux" "aarch64-macosx"))

(define (native-package)
  (define platform (current-native-platform))
  (and (member platform native-platforms) (string-append "xgboost-" platform)))

(define library-file
  (string-append "libxgbcompat" (bytes->string/utf-8 (system-type 'so-suffix))))

;; A fetched location's own directory holds upstream's CUDA files alone.
(define (library-dir location)
  (match location
    [(fetched _ package) (native-location-dir package)]
    [_ (native-location-dir location)]))

(define (holds-library? dir)
  (file-exists? (build-path dir library-file)))

(define (info-field dir key)
  (define info (get-info/full dir))
  (and info (info key (lambda () #f))))

(define (override-location)
  (match (getenv override-variable)
    [(or #f "") #f]
    [dir
     (~> (build-path dir "lib") path->complete-path simplify-path override)]))

(define (staged-location dir)
  (and (holds-library? dir) (staged dir)))

(define (package-main package)
  (collection-file-path "main.rkt" package #:fail (lambda (_) #f)))

(define (package-location)
  (define package (native-package))
  (match (and package (package-main package))
    [#f #f]
    [main
     (define root (simplify-path (path-only main)))
     (with-handlers ([exn:fail? (lambda (e) (broken root (exn-message e)))])
       (packaged (simplify-path (dynamic-require main 'native-libs-dir))
                 root
                 (info-field root 'version)
                 (info-field root 'xgboost-version)))]))

;; -> why the CUDA library cannot stand in for the package's libxgboost, or #f
(define (cuda-mismatch location)
  (define wanted (cuda-wheel-version (current-cuda-wheel)))
  (match location
    [(packaged _ _ _ (== wanted)) #f]
    [(packaged _ _ _ found)
     (define package (native-package))
     (format "it is XGBoost ~a, but the package ~a ~a; ~a"
             wanted
             package
             (if found
                 (format "holds XGBoost ~a" found)
                 "does not say which one it holds")
             (update-advice package))]
    [_ #f]))

(define (installed-location)
  (match (package-location)
    [(? packaged? package)
     (match (and (not (cuda-mismatch package)) (locate-cuda-library))
       [#f package]
       [cuda-dir (fetched cuda-dir package)])]
    [broken-or-missing broken-or-missing]))

(define (native-package-modules #:installed? installed?)
  (match (native-package)
    [(? string? package)
     #:when (or (not installed?) (package-main package))
     `((module (lib ,(string-append package "/main.rkt")) #f))]
    [_ '()]))

(define (embedded-location modules)
  (match modules
    [(list module)
     (with-handlers ([exn:missing-module? (lambda (_) #f)])
       (embedded (dynamic-require module 'native-libs-dir)))]
    [_ #f]))

(define (locate-native-library staged-dir [embedded-modules '()])
  (define staged-libs (~> staged-dir path->complete-path simplify-path))
  (or (override-location)
      (staged-location staged-libs)
      (installed-location)
      (embedded-location embedded-modules)
      (missing staged-libs)))

(define override-advice
  (format "to use a libxgbcompat built by hand, set ~a to the directory whose lib/ holds it"
          override-variable))

(define (update-advice package)
  (format "update both with `raco pkg update xgboost ~a`" package))

(define (reinstall-advice package)
  (format "reinstall it with `raco pkg remove --force ~a` and `raco pkg install ~a`" package package))

(define (missing-message dir)
  (match (native-package)
    [#f
     (format (string-append "libxgbcompat is not installed: xgboost ships it for x86_64 Linux, "
                            "aarch64 Linux and arm64 macOS, not ~a\n  looked in: ~a\n  ~a")
             (current-native-platform)
             dir
             override-advice)]
    [package
     (format (string-append "libxgbcompat is not installed: the package ~a is missing\n"
                            "  looked in: ~a\n  install it with `raco pkg install ~a`; ~a")
             package
             dir
             package
             override-advice)]))

(define (older-version? found wanted)
  (and (valid-version? found) (valid-version? wanted) (version<? found wanted)))

(define (native-library-problem location xgboost-dir)
  (define package (native-package))
  (match location
    [(fetched _ its-package) (native-library-problem its-package xgboost-dir)]
    [(missing dir) (missing-message dir)]
    [(broken root cause)
     (format "the package ~a is installed but would not load\n  found in: ~a\n  it said: ~a\n  ~a"
             package
             root
             cause
             (reinstall-advice package))]
    [(override dir)
     #:when (not (holds-library? dir))
     (format "libxgbcompat is not where ~a points\n  looked in: ~a\n  unset it, or ~a"
             override-variable
             dir
             override-advice)]
    [(packaged dir _ _ _)
     #:when (not (holds-library? dir))
     (format "the package ~a holds no libxgbcompat\n  looked in: ~a\n  ~a"
             package
             dir
             (reinstall-advice package))]
    [(packaged _ root found _)
     (define wanted (info-field xgboost-dir 'native-version))
     (and (older-version? found wanted)
          (format (string-append "the package ~a is version ~a, but this xgboost needs version ~a "
                                 "or later\n  found in: ~a\n  ~a")
                  package
                  found
                  wanted
                  root
                  (update-advice package)))]
    [_ #f]))

(define (shadowed-package-message location)
  (match (package-location)
    [(packaged dir root _ _)
     #:when (holds-library? dir)
     (format (string-append "a staged libxgbcompat is loaded instead of the package ~a\n"
                            "  found in: ~a\n  the package is in: ~a\n  "
                            "delete the staged one to use the package")
             (native-package)
             (native-location-dir location)
             root)]
    [_ #f]))

(define (rebuild-advice location)
  (match location
    [(or (? packaged?) (? fetched?)) (update-advice (native-package))]
    [(? embedded?) "build the executable again, with matching versions of the packages"]
    [(? override?) (format "rebuild the library ~a names, or unset it" override-variable)]
    [(? staged?) "rebuild it, or delete it to use the native package"]))

(define (load-advice location reason)
  (define no-libstdc++? (regexp-match? #rx"libstdc[+][+].*No such file" reason))
  (match location
    [(fetched cuda-dir _)
     (format "it was loaded with the CUDA library in ~a; XGBOOST_DEVICE=cpu loads it without" cuda-dir)]
    [(or (override dir) (staged dir))
     #:when no-libstdc++?
     (format "set LD_LIBRARY_PATH to a directory that holds libstdc++.so.6, or put one in ~a"
             (build-path dir "fallback"))]
    [(? packaged?)
     #:when no-libstdc++?
     (reinstall-advice (native-package))]
    [_ (rebuild-advice location)]))

(define (unloadable-message location reason)
  (format "libxgbcompat was found but would not load\n  found in: ~a\n  the loader said: ~a\n  ~a"
          (library-dir location)
          reason
          (load-advice location reason)))

(define (wrong-abi-message location found wanted)
  (format "libxgbcompat has ~a, but this xgboost needs ABI version ~a\n  found in: ~a\n  ~a"
          (if found
              (format "ABI version ~a" found)
              "no ABI version")
          wanted
          (library-dir location)
          (rebuild-advice location)))

(define (missing-export-message location name)
  (format "libxgbcompat lacks the export for ~a\n  found in: ~a\n  ~a"
          name
          (library-dir location)
          (rebuild-advice location)))
