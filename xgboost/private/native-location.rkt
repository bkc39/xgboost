#lang racket/base

(require (only-in file/sha1 bytes->hex-string)
         (only-in racket/match match match-define)
         (only-in racket/path file-name-from-path find-relative-path path-only)
         (only-in setup/getinfo get-info/full))

(provide (struct-out native-location)
         current-native-platform
         file-sha256
         library-file
         locate-native-library
         manifest-problem
         missing-export-message
         native-library-problem
         override-location
         required-native-version
         wrong-abi-message
         unloadable-message)

(struct native-location (kind dir root version cause) #:transparent)

(define override-variable "XGBOOST_NATIVE_LIB_PATH")

(define native-platforms '("x86_64-linux" "aarch64-linux" "aarch64-macosx"))

(define current-native-platform
  (make-parameter (regexp-replace #rx"-natipkg$" (path->string (system-library-subpath #f)) "")))

(define (native-package)
  (define platform (current-native-platform))
  (and (member platform native-platforms) (string-append "xgboost-" platform)))

(define library-file
  (string-append "libxgbcompat" (bytes->string/utf-8 (system-type 'so-suffix))))

(define (holds-library? dir)
  (file-exists? (build-path dir library-file)))

(define (info-field dir key)
  (define info (get-info/full dir))
  (and info (info key (lambda () #f))))

(define (required-native-version xgboost-dir)
  (info-field xgboost-dir 'native-version))

(define (override-location)
  (match (getenv override-variable)
    [(or #f "") #f]
    [dir
     (define lib (simplify-path (path->complete-path (build-path dir "lib"))))
     (native-location 'override lib #f #f #f)]))

(define (staged-location dir)
  (and (holds-library? dir) (native-location 'staged dir #f #f #f)))

(define (package-location)
  (define package (native-package))
  (match (and package (collection-file-path "main.rkt" package #:fail (lambda (_) #f)))
    [#f #f]
    [main
     (define root (simplify-path (path-only main)))
     (with-handlers ([exn:fail? (lambda (e)
                                  (native-location 'broken root root #f (exn-message e)))])
       (native-location 'package
                        (simplify-path (dynamic-require main 'native-libs-dir))
                        root
                        (info-field root 'version)
                        #f))]))

(define (locate-native-library staged-dir)
  (define staged (simplify-path (path->complete-path staged-dir)))
  (or (override-location)
      (staged-location staged)
      ;; A fetched CUDA library goes here, ahead of the CPU one in the package.
      (package-location)
      (native-location 'missing staged #f #f #f)))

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

(define (native-library-problem location wanted)
  (define package (native-package))
  (match location
    [(native-location 'missing dir _ _ _) (missing-message dir)]
    [(native-location 'broken _ root _ cause)
     (format "the package ~a is installed but would not load\n  found in: ~a\n  it said: ~a\n  ~a"
             package
             root
             cause
             (reinstall-advice package))]
    [(native-location 'override dir _ _ _)
     #:when (not (holds-library? dir))
     (format "libxgbcompat is not where ~a points\n  looked in: ~a\n  unset it, or ~a"
             override-variable
             dir
             override-advice)]
    [(native-location 'package dir _ _ _)
     #:when (not (holds-library? dir))
     (format "the package ~a holds no libxgbcompat\n  looked in: ~a\n  ~a"
             package
             dir
             (reinstall-advice package))]
    [(native-location 'package _ root found _)
     #:when (not (equal? found wanted))
     (format "the package ~a is version ~a, but this xgboost needs version ~a\n  found in: ~a\n  ~a"
             package
             (or found "unknown")
             (or wanted "unknown")
             root
             (update-advice package))]
    [_ #f]))

(define (rebuild-advice location)
  (match (native-location-kind location)
    ['package (update-advice (native-package))]
    ['override (format "rebuild the library ~a names, or unset it" override-variable)]
    ['staged "rebuild it, or delete it to use the native package"]))

(define libstdc++-advice
  (string-append "it needs the system's libstdc++, which a Racket from Nix does not look for: "
                 "set LD_LIBRARY_PATH to a directory that holds libstdc++.so.6"))

(define (unloadable-message location reason)
  (format "libxgbcompat was found but would not load\n  found in: ~a\n  the loader said: ~a\n  ~a"
          (native-location-dir location)
          reason
          (if (regexp-match? #rx"libstdc[+][+].*No such file" reason)
              libstdc++-advice
              (rebuild-advice location))))

(define (wrong-abi-message location found wanted)
  (format "libxgbcompat has ~a, but this xgboost needs ABI version ~a\n  found in: ~a\n  ~a"
          (if found
              (format "ABI version ~a" found)
              "no ABI version")
          wanted
          (native-location-dir location)
          (rebuild-advice location)))

(define (missing-export-message location name)
  (format "libxgbcompat lacks the export for ~a\n  found in: ~a\n  ~a"
          name
          (native-location-dir location)
          (rebuild-advice location)))

(define (file-sha256 path)
  (bytes->hex-string (call-with-input-file* path sha256-bytes)))

(define (listed-file-problem dir name sha256 size)
  (define path (build-path dir name))
  (cond
    [(not (file-exists? path)) (format "~a is missing" name)]
    [(not (= (file-size path) size))
     (format "~a has ~a bytes, but the manifest says ~a" name (file-size path) size)]
    [(not (equal? (file-sha256 path) sha256))
     (format "~a has sha256 ~a, but the manifest says ~a" name (file-sha256 path) sha256)]
    [else #f]))

(define (unlisted-file-problem dir names)
  (for/first ([path (in-directory dir)]
              #:when (file-exists? path)
              #:unless (member (path->string (find-relative-path dir path)) names))
    (format "~a is not in the manifest" (find-relative-path dir path))))

(define (files-problem dir files)
  (match files
    [(list (list names (list 'sha256 sha256s) (list 'size sizes)) ..1) ;; noqa
     (or (for/or ([name (in-list names)]
                  [sha256 (in-list sha256s)]
                  [size (in-list sizes)])
           (listed-file-problem dir name sha256 size))
         (unlisted-file-problem dir names))]
    [_ "the manifest lists no files"]))

(define (read-manifest-files path)
  (match (call-with-input-file* path read)
    [(list _ ... (cons 'files files) _ ...) files] ;; noqa
    [_ '()]))

(define (manifest-problem location)
  (match-define (native-location _ dir root _ _) location)
  (define path (build-path root "manifest.rktd"))
  (define problem
    (with-handlers ([exn:fail:read? (lambda (e) (format "the manifest is unreadable: ~a" (exn-message e)))])
      (cond
        [(file-exists? path) (files-problem dir (read-manifest-files path))]
        [else (format "it has no ~a" (file-name-from-path path))])))
  (and problem
       (format "the package ~a does not match its manifest: ~a\n  found in: ~a\n  ~a"
               (native-package)
               problem
               root
               (reinstall-advice (native-package)))))
