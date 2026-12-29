#lang racket/base

(module+ test
  (require (only-in compiler/find-exe find-exe)
           (only-in racket/file
                    copy-directory/files
                    delete-directory/files
                    display-to-file
                    file->string
                    make-parent-directory*
                    write-to-file)
           (only-in racket/list check-duplicates)
           (only-in racket/match match match-define)
           racket/runtime-path
           (only-in racket/system system*)
           (only-in rackunit
                    check-equal?
                    check-exn
                    check-false
                    check-pred
                    check-regexp-match
                    check-true
                    test-case)
           (only-in setup/getinfo get-info/full)
           (only-in setup/matching-platform matching-platform?)
           (only-in "../private/cuda-library.rkt" cuda-dir)
           (only-in "../private/cuda-wheel.rkt"
                    cuda-wheel-members
                    current-cuda-wheels
                    wheel-member-path
                    wheel-member-size)
           (only-in "../private/install-xgboost-native.rkt" pre-installer)
           (only-in "../private/native-library.rkt"
                    abi-version
                    libstdc++-fallback
                    load-native-library
                    staged-library-problems)
           (only-in "../private/native-location.rkt"
                    current-native-platform
                    library-dir
                    library-file
                    locate-native-library
                    native-library-problem
                    native-package
                    override?
                    packaged?
                    staged
                    staged?)
           (only-in "fixtures.rkt" call-with-temporary-directory compile-stub! stubs?))

  (define-runtime-path xgboost-dir "..")

  (define override-variable "XGBOOST_NATIVE_LIB_PATH")

  (define wanted "0.10")

  (define (put! contents . path)
    (define file (apply build-path path))
    (make-parent-directory* file)
    (display-to-file contents file #:exists 'truncate))

  (define (put-module! form . path)
    (define file (apply build-path path))
    (make-parent-directory* file)
    (write-to-file form file #:exists 'truncate))

  (define (call-with-environment override proc)
    (call-with-temporary-directory
     (lambda (dir)
       (parameterize ([current-environment-variables
                       (environment-variables-copy (current-environment-variables))])
         (putenv override-variable (if override (path->string (build-path dir override)) ""))
         (put-module! `(module info setup/infotab
                         (define native-version ,wanted)) ;; noqa
                      dir
                      "xgboost"
                      "info.rkt")
         (proc dir)))))

  (define package-main
    '(module main racket/base
       (require racket/runtime-path)
       (provide native-libs-dir)
       (define-runtime-path native-libs-dir "native-libs")))

  (define (put-package! root version main) ;; noqa
    (put-module! `(module info setup/infotab
                    (define version ,version)) ;; noqa
                 root
                 "info.rkt")
    (put-module! main root "main.rkt"))

  (define (call-with-package proc #:version [version wanted] #:main [main package-main])
    (call-with-environment
     #f
     (lambda (dir)
       (define root (build-path dir "collects" "xgboost-aarch64-macosx"))
       (put-package! root version main)
       (put! "shim" root "native-libs" library-file)
       (parameterize ([current-native-platform "aarch64-macosx"]
                      [current-library-collection-paths
                       (cons (build-path dir "collects") (current-library-collection-paths))])
         (proc root (build-path dir "xgboost"))))))

  (define (staged-dir xgboost)
    (build-path xgboost "native-libs"))

  (define (locate xgboost)
    (locate-native-library (staged-dir xgboost)))

  (define (problem xgboost)
    (native-library-problem (locate xgboost) xgboost))

  (define (pre-install-warnings xgboost)
    (define err (open-output-string))
    (parameterize ([current-error-port err]
                   [current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (putenv "PLT_PKG_BUILD_SERVICE" "1")
      (pre-installer #f xgboost #f))
    (get-output-string err))

  (test-case "the override outranks a staged library, which outranks the package"
    (call-with-package (lambda (_root xgboost)
                         (check-pred packaged? (locate xgboost))
                         (put! "staged" (staged-dir xgboost) library-file)
                         (check-pred staged? (locate xgboost))
                         (putenv override-variable "/elsewhere")
                         (check-pred override? (locate xgboost)))))

  (test-case "an override without the library is refused"
    (call-with-environment "override"
                           (lambda (dir)
                             (check-regexp-match
                              #rx"not where XGBOOST_NATIVE_LIB_PATH points.*override/lib"
                              (problem (build-path dir "xgboost"))))))

  (test-case "a platform with no package names the platforms that have one"
    (call-with-environment
     #f
     (lambda (dir)
       (parameterize ([current-native-platform "ppc64-linux"])
         (check-regexp-match #rx"x86_64 Linux, aarch64 Linux and arm64 macOS, not ppc64-linux"
                             (problem (build-path dir "xgboost")))))))

  (define (dependencies-for subpath)
    (for/list ([dep (in-list ((get-info/full xgboost-dir) 'deps))]
               #:when (match dep
                        [(list* _ '#:platform platform _)
                         (matching-platform? platform
                                             #:system-library-subpath (string->path subpath))]
                        [_ #f]))
      (match-define (cons name _) dep)
      name))

  (test-case "no package has two platform entries, which fail `raco pkg update --all-platforms`"
    (check-false (check-duplicates (for/list ([dep (in-list ((get-info/full xgboost-dir) 'deps))]
                                              #:when (pair? dep))
                                     (car dep)))))

  (test-case "every name of a platform brings its package, and finds it"
    (for ([subpath (in-list '("x86_64-linux" "x86_64-linux-natipkg"
                                             "aarch64-linux"
                                             "aarch64-linux-natipkg"
                                             "aarch64-macosx"
                                             "aarch64-darwin"))]
          [package (in-list '("xgboost-x86_64-linux" "xgboost-x86_64-linux"
                                                     "xgboost-aarch64-linux"
                                                     "xgboost-aarch64-linux"
                                                     "xgboost-aarch64-macosx"
                                                     "xgboost-aarch64-macosx"))])
      (check-equal? (dependencies-for subpath) (list package))
      (parameterize ([current-native-platform subpath])
        (check-equal? (native-package) package)))
    (call-with-package (lambda (_root xgboost)
                         (parameterize ([current-native-platform "aarch64-darwin"])
                           (check-pred packaged? (locate xgboost))))))

  (test-case "a missing package is named, and does not fail the install"
    (call-with-environment
     #f
     (lambda (dir)
       (parameterize ([current-native-platform "aarch64-macosx"]
                      [current-library-collection-links '()])
         (check-regexp-match
          #rx"the package xgboost-aarch64-macosx is missing.*raco pkg install xgboost-aarch64-macosx"
          (pre-install-warnings (build-path dir "xgboost")))))))

  (test-case "a package of the wanted version, or a newer one, installs"
    (for ([version (in-list (list wanted "0.10.1" "0.11" "1.0"))])
      (call-with-package #:version version
                         (lambda (_root xgboost)
                           (check-false (problem xgboost))
                           (check-equal? (pre-install-warnings xgboost) "")))))

  (test-case "an older package is refused, and both versions named"
    (define message
      #rx"is version 0.9, but this xgboost needs version 0.10 or later.*raco pkg update")
    (call-with-package #:version "0.9"
                       (lambda (_root xgboost)
                         (check-regexp-match message (problem xgboost))
                         (check-exn message (lambda () (pre-install-warnings xgboost))))))

  (test-case "a package that does not load says why"
    (call-with-package #:main '(module main racket/base
                                 (provide native-libs-dir)
                                 (define native-libs-dir (error "cut short"))) ;; noqa
                       (lambda (_root xgboost)
                         (check-regexp-match #rx"installed but would not load.*cut short.*reinstall"
                                             (problem xgboost)))))

  (test-case "a package without the library is refused"
    (call-with-package (lambda (root xgboost)
                         (delete-file (build-path root "native-libs" library-file))
                         (check-regexp-match #rx"holds no libxgbcompat" (problem xgboost)))))

  (test-case "the override's libraries are copied, a release build's directories too"
    (call-with-environment
     "override"
     (lambda (dir)
       (define xgboost (build-path dir "xgboost"))
       (define installed (staged-dir xgboost))
       (define lib (build-path dir "override" "lib"))
       (put! "old" installed library-file)
       (put! "new" lib library-file)
       (put! "upstream" lib "xgboost" "lib" "libxgboost")
       (put! "unrelated" lib "cmake" "config")
       (check-equal? (pre-install-warnings xgboost) "")
       (check-equal? (file->string (build-path installed library-file)) "new")
       (check-equal? (file->string (build-path installed "xgboost" "lib" "libxgboost")) "upstream")
       (check-false (directory-exists? (build-path installed "cmake"))))))

  (test-case "the bundled libstdc++ is for a system without one"
    (call-with-environment
     #f
     (lambda (dir)
       (define (fallback system?)
         (libstdc++-fallback dir #:system? (lambda () system?)))
       (check-false (fallback #f))
       (put! "bundled" dir "fallback" "libstdc++.so.6")
       (check-equal? (fallback #f) (build-path dir "fallback" "libstdc++.so.6"))
       (check-false (fallback #t)))))

  (define installed-library (locate xgboost-dir))

  (test-case "installing over a staged library warns when it shadows the package or would not load"
    (call-with-package
     (lambda (_root xgboost)
       (put! "not a library" (staged-dir xgboost) library-file)
       (define warnings (pre-install-warnings xgboost))
       (check-regexp-match
        #rx"staged libxgbcompat is loaded instead of the package xgboost-aarch64-macosx.*delete"
        warnings)
       (check-regexp-match #rx"found but would not load" warnings))))

  (test-case "installing over a staged library warns of its ABI version, and only of that"
    (define location (staged (library-dir installed-library)))
    (parameterize ([current-native-platform "ppc64-linux"])
      (check-equal? (staged-library-problems location xgboost-dir) '())
      (check-regexp-match #rx"needs ABI version 99.*delete it to use the native package"
                          (apply string-append
                                 (staged-library-problems location xgboost-dir #:abi 99)))))

  (test-case "a library of another ABI version names both versions"
    (check-exn (regexp (format "has ABI version ~a, but this xgboost needs ABI version 99.*found in"
                               abi-version))
               (lambda () (load-native-library installed-library xgboost-dir #:abi 99))))

  ;; ABI 1 has the same free functions, but they return no status.
  (when stubs?
    (test-case "a staged library of ABI version 1 is refused"
      (call-with-temporary-directory
       (lambda (dir)
         (compile-stub! (build-path dir library-file) "-DABI=1")
         (check-exn (regexp (format "has ABI version 1, but this xgboost needs ABI version ~a.*~a"
                                    abi-version
                                    "delete it to use the native package"))
                    (lambda () (load-native-library (staged dir) xgboost-dir)))))))

  (test-case "a file that is no library says what the loader said"
    (call-with-environment
     #f
     (lambda (dir)
       (put! "not a library" dir library-file)
       (check-exn #rx"found but would not load.*the loader said.*delete it to use the native package"
                  (lambda () (load-native-library (staged dir) xgboost-dir))))))

  (define (raco . args)
    (check-true (apply system* (find-exe) "-l-" "raco" args)))

  (define (copy-raw-layer! collects)
    (define copy (build-path collects "xgboost"))
    (define (copy-source! . path)
      (define target (apply build-path copy path))
      (make-parent-directory* target)
      (copy-file (apply build-path xgboost-dir path) target #t))
    (copy-source! "info.rkt")
    (for* ([dir (in-list '("foreign/raw" "private"))]
           [file (in-list (directory-list (build-path xgboost-dir dir)))]
           #:when (regexp-match? #rx"[.]rktd?$" (path->string file)))
      (copy-source! dir file))
    (copy-source! "foreign" "raw.rkt"))

  (define (put-false-cuda-library! addon-dir)
    (define wheel (car (current-cuda-wheels)))
    (for ([member (in-list (cuda-wheel-members wheel))])
      (define file (build-path (cuda-dir addon-dir wheel) (wheel-member-path member)))
      (put! "" file)
      (call-with-output-file* file
                              #:exists 'update
                              (lambda (out) (file-truncate out (wheel-member-size member))))))

  (define (run program)
    (define out (open-output-string))
    (parameterize ([current-output-port out]
                   [current-error-port out])
      (system* program))
    (get-output-string out))

  ;; Racket's `raco distribute` takes a -darwin system, as a Racket from Nix
  ;; calls macOS, for one with ELF executables, and crashes.
  (define distributes?
    (not (regexp-match? #rx"-darwin$" (path->string (system-library-subpath #f)))))

  (unless distributes?
    (displayln "native-test: testing the program of `raco exe`, as `raco distribute` crashes on -darwin"))

  (define (distribute! dir collects exe)
    (raco "distribute" (build-path dir "bundle") exe)
    (for ([gone (in-list (list collects exe))])
      (delete-directory/files gone))
    (build-path dir "bundle" "bin" "program"))

  (test-case "a distributed program loads the library it carries, or the override's"
    (call-with-environment
     #f
     (lambda (dir)
       (define collects (build-path dir "collects"))
       (define package
         (build-path collects (string-append "xgboost-" (current-native-platform))))
       (define libs (library-dir installed-library))
       (copy-raw-layer! collects)
       (put-package! package "99.0" package-main)
       (copy-directory/files libs (build-path package "native-libs"))
       (parameterize ([current-library-collection-paths
                       (cons collects (current-library-collection-paths))])
         (check-equal? (pre-install-warnings (build-path collects "xgboost")) ""))
       (put-module! '(module program racket/base
                       (require (only-in xgboost/foreign/raw xgb-version/raw))
                       (display (xgb-version/raw)))
                    dir
                    "program.rkt")
       (define exe (build-path dir "program"))
       (parameterize ([current-environment-variables
                       (environment-variables-copy (current-environment-variables))])
         (putenv "PLTCOLLECTS" (format "~a:" collects))
         (raco "exe" "-o" exe (build-path dir "program.rkt")))
       (define program
         (if distributes?
             (distribute! dir collects exe)
             exe))
       (put-false-cuda-library! (build-path dir "addon"))
       (putenv "PLTADDONDIR" (path->string (build-path dir "addon")))
       (check-regexp-match #px"^\\d+[.]\\d+[.]\\d+$" (run program))
       (putenv override-variable (path->string (build-path dir "elsewhere")))
       (check-regexp-match #rx"not where XGBOOST_NATIVE_LIB_PATH points.*elsewhere/lib" (run program))
       (make-file-or-directory-link libs (build-path dir "lib"))
       (putenv override-variable (path->string dir))
       (check-regexp-match #px"^\\d+[.]\\d+[.]\\d+$" (run program))))))
