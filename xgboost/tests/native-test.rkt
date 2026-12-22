#lang racket/base

(module+ test
  (require (only-in racket/file
                    delete-directory/files
                    display-to-file
                    file->string
                    make-parent-directory*
                    make-temporary-directory
                    write-to-file)
           ;; whole-module: define-runtime-path needs bindings only-in strips
           racket/runtime-path
           (only-in rackunit check-equal? check-exn check-false check-regexp-match test-case)
           (only-in "../private/install-xgboost-native.rkt" pre-installer)
           (only-in "../private/native-library.rkt" abi-version load-native-library)
           (only-in "../private/native-location.rkt"
                    current-native-platform
                    file-sha256
                    library-file
                    locate-native-library
                    manifest-problem
                    native-library-problem
                    native-location
                    native-location-kind
                    required-native-version))

  (define-runtime-path xgboost-dir "..")

  (define wanted (required-native-version xgboost-dir))

  (define (put! contents . path)
    (define file (apply build-path path))
    (make-parent-directory* file)
    (display-to-file contents file #:exists 'truncate))

  (define (call-with-environment override proc)
    (define dir (make-temporary-directory "xgboost-native-~a"))
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (putenv "XGBOOST_NATIVE_LIB_PATH" (if override (path->string (build-path dir override)) ""))
      (dynamic-wind void (lambda () (proc dir)) (lambda () (delete-directory/files dir)))))

  (define package-main
    (string-append "#lang racket/base\n(require racket/runtime-path)\n(provide native-libs-dir)\n"
                   "(define-runtime-path native-libs-dir \"native-libs\")\n"))

  (define (write-manifest! root names)
    (write-to-file `((platform "aarch64-macosx")
                     (files ,@(for/list ([name (in-list names)])
                                (define file (build-path root "native-libs" name))
                                `(,name (sha256 ,(file-sha256 file)) (size ,(file-size file))))))
                   (build-path root "manifest.rktd")
                   #:exists 'truncate))

  (define (call-with-package proc #:version [version wanted] #:main [main package-main])
    (call-with-environment
     #f
     (lambda (dir)
       (define root (build-path dir "collects" "xgboost-aarch64-macosx"))
       (put! (format "#lang info\n(define version ~s)\n" version) root "info.rkt")
       (put! main root "main.rkt")
       (put! "shim" root "native-libs" library-file)
       (put! "upstream" root "native-libs" "xgboost" "lib" "libxgboost")
       (write-manifest! root (list library-file "xgboost/lib/libxgboost"))
       (parameterize ([current-native-platform "aarch64-macosx"]
                      [current-library-collection-paths
                       (cons (build-path dir "collects") (current-library-collection-paths))])
         (proc root (build-path dir "staged"))))))

  (define (package-problem staged)
    (define location (locate-native-library staged))
    (or (native-library-problem location wanted) (manifest-problem location)))

  (define (run-pre-installer dir)
    (put! (format "#lang info\n(define native-version ~s)\n" wanted) dir "info.rkt")
    (pre-installer #f dir #f))

  (test-case "the override outranks a staged library, which outranks the package"
    (call-with-package (lambda (_root staged)
                         (define (kind)
                           (native-location-kind (locate-native-library staged)))
                         (check-equal? (kind) 'package)
                         (put! "staged" staged library-file)
                         (check-equal? (kind) 'staged)
                         (putenv "XGBOOST_NATIVE_LIB_PATH" "/elsewhere")
                         (check-equal? (kind) 'override))))

  (test-case "an override without the library is refused"
    (call-with-environment
     "override"
     (lambda (dir)
       (check-regexp-match #rx"not where XGBOOST_NATIVE_LIB_PATH points.*override/lib"
                           (native-library-problem (locate-native-library dir) wanted)))))

  (test-case "a platform with no package names the platforms that have one"
    (call-with-environment
     #f
     (lambda (dir)
       (parameterize ([current-native-platform "ppc64-linux"])
         (check-regexp-match #rx"x86_64 Linux, aarch64 Linux and arm64 macOS, not ppc64-linux"
                             (native-library-problem (locate-native-library dir) wanted))))))

  (test-case "a missing package is named, and does not fail the install"
    (define err (open-output-string))
    (call-with-environment
     #f
     (lambda (dir)
       (parameterize ([current-native-platform "aarch64-macosx"]
                      [current-library-collection-links '()]
                      [current-error-port err])
         (run-pre-installer dir))))
    (check-regexp-match
     #rx"the package xgboost-aarch64-macosx is missing.*raco pkg install xgboost-aarch64-macosx"
     (get-output-string err)))

  (test-case "an intact package passes"
    (call-with-package (lambda (_root staged) (check-false (package-problem staged)))))

  (test-case "a package of another version names both versions"
    (call-with-package #:version "0.0"
                       (lambda (_root staged)
                         (check-regexp-match
                          (format "is version 0.0, but this xgboost needs version ~a.*raco pkg update"
                                  (regexp-quote wanted))
                          (package-problem staged)))))

  (test-case "a package that does not load says why"
    (call-with-package #:main
                       (string-append "#lang racket/base\n(provide native-libs-dir)\n"
                                      "(define native-libs-dir (error \"cut short\"))\n")
                       (lambda (_root staged)
                         (check-regexp-match #rx"installed but would not load.*cut short.*reinstall"
                                             (package-problem staged)))))

  (test-case "a package without the library is refused"
    (call-with-package (lambda (root staged)
                         (delete-file (build-path root "native-libs" library-file))
                         (check-regexp-match #rx"holds no libxgbcompat"
                                             (package-problem staged)))))

  (define (check-tampered tamper! expected)
    (call-with-package (lambda (root staged)
                         (tamper! root)
                         (check-regexp-match expected (package-problem staged))
                         (check-exn expected (lambda () (run-pre-installer (build-path root 'up)))))))

  (test-case "a tampered package is refused at install"
    (define (upstream root)
      (build-path root "native-libs" "xgboost" "lib" "libxgboost"))
    (check-tampered (lambda (root) (put! "Upstream" (upstream root)))
                    #rx"xgboost/lib/libxgboost has sha256 .* but the manifest says")
    (check-tampered (lambda (root) (put! "longer than it was" (upstream root)))
                    #rx"xgboost/lib/libxgboost has 18 bytes, but the manifest says 8")
    (check-tampered (lambda (root) (delete-file (upstream root)))
                    #rx"xgboost/lib/libxgboost is missing")
    (check-tampered (lambda (root) (put! "extra" root "native-libs" "libextra"))
                    #rx"libextra is not in the manifest")
    (check-tampered (lambda (root) (delete-file (build-path root "manifest.rktd")))
                    #rx"it has no manifest.rktd")
    (check-tampered (lambda (root) (put! "((files" root "manifest.rktd")) #rx"manifest is unreadable")
    (check-tampered (lambda (root) (put! "((files))" root "manifest.rktd"))
                    #rx"manifest lists no files"))

  (test-case "the override's libraries are copied, a release build's directories too"
    (call-with-environment
     "override"
     (lambda (dir)
       (define installed (build-path dir "installed"))
       (define lib (build-path dir "override" "lib"))
       (put! "old" installed "native-libs" library-file)
       (put! "new" lib library-file)
       (put! "upstream" lib "xgboost" "lib" "libxgboost")
       (put! "unrelated" lib "cmake" "config")
       (run-pre-installer installed)
       (check-equal? (file->string (build-path installed "native-libs" library-file)) "new")
       (check-equal? (file->string (build-path installed "native-libs" "xgboost" "lib" "libxgboost"))
                     "upstream")
       (check-false (directory-exists? (build-path installed "native-libs" "cmake"))))))

  (define installed-library (locate-native-library (build-path xgboost-dir "native-libs")))

  (test-case "a library of another ABI version names both versions"
    (check-exn (regexp (format "has ABI version ~a, but this xgboost needs ABI version 99.*found in"
                               abi-version))
               (lambda () (load-native-library installed-library wanted #:abi 99))))

  (test-case "a file that is no library says what the loader said"
    (call-with-environment
     #f
     (lambda (dir)
       (put! "not a library" dir library-file)
       (check-exn #rx"found but would not load.*the loader said.*delete it to use the native package"
                  (lambda ()
                    (load-native-library (native-location 'staged dir #f #f #f) wanted)))))))
