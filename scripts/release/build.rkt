#lang racket/base

(require (only-in racket/cmdline command-line)
         (only-in racket/file
                  delete-directory/files
                  make-directory*
                  make-temporary-directory)
         (only-in racket/list append-map)
         (only-in racket/match match match-define)
         (only-in racket/path file-name-from-path find-relative-path path-only)
         (only-in racket/port with-output-to-string)
         (only-in racket/pretty pretty-write)
         (only-in racket/string string-join string-suffix? string-trim)
         (only-in racket/system system*)
         (only-in "../../xgboost/private/file-sha256.rkt" file-sha256)
         (only-in "../../xgboost/private/native-platform.rkt" current-native-platform)
         (only-in "gates.rkt" binary-problems inspect-binary)
         (only-in "pins.rkt"
                  check-versions
                  download-members
                  download-sha256
                  download-size
                  download-url
                  header-download
                  native-dir
                  pin-downloads
                  pin-image
                  platform-pin
                  repository
                  upstream-version))

(provide write-info!)

(define (tool name)
  (or (find-executable-path name) (raise-user-error 'release "~a is not installed" name)))

(define (run name . args)
  (unless (apply system* (tool name) args)
    (raise-user-error 'release "~a ~a failed" name args)))

(define (output name . args)
  (string-trim (with-output-to-string (lambda () (apply run name args)))))

(define (call-with-temporary-directory proc)
  (define dir (simplify-path (make-temporary-directory "xgboost-native-~a")))
  (dynamic-wind void (lambda () (proc dir)) (lambda () (delete-directory/files dir))))

(define (fetch! d dir)
  (define file (build-path dir (file-name-from-path (download-url d))))
  (run "curl" "-fsSL" "--retry" "3" "-o" file (download-url d))
  (define found (list (file-size file) (file-sha256 file)))
  (define wanted (list (download-size d) (download-sha256 d)))
  (unless (equal? found wanted)
    (raise-user-error 'release "~a is ~a, not the pinned ~a" (download-url d) found wanted))
  file)

(define (unpack! archive dir)
  (make-directory* dir)
  (match (path->string archive)
    [(regexp #rx"[.]whl$") (run "unzip" "-q" archive "-d" dir)]
    [(regexp #rx"[.]tar[.]gz$") (run "tar" "-xzf" archive "-C" dir)]
    [(regexp #rx"[.]conda$")
     (run "unzip" "-q" archive "-d" dir)
     (for ([part (in-list (directory-list dir #:build? #t))]
           #:when (string-suffix? (path->string part) ".tar.zst"))
       (define tar (path-replace-extension part #""))
       (run "zstd" "-qd" part "-o" tar)
       (run "tar" "-xf" tar "-C" dir))]))

(define (place-members! d work package)
  (define dir (make-temporary-directory "archive-~a" #:base-dir work))
  (define unpacked (build-path dir "unpacked"))
  (unpack! (fetch! d dir) unpacked)
  (for ([member (in-list (download-members d))])
    (match-define (list source dest) member)
    (define target (build-path package dest))
    (make-directory* (path-only target))
    (copy-file (build-path unpacked source) target))
  unpacked)

(define (compile-shim! pin headers libs)
  (define cpp (simplify-path (build-path repository "cpp")))
  (define script (simplify-path (build-path repository "scripts" "release" "build-shim.sh")))
  (match (pin-image pin)
    [#f (output "bash" script cpp headers libs)]
    [image
     (define (mount source target mode)
       (list "-v" (format "~a:~a:~a" source target mode)))
     (apply output
            `("docker" "run" "--rm" "--network" "none" "--user"
                       ,(format "~a:~a" (output "id" "-u") (output "id" "-g"))
                       ,@(mount cpp "/cpp" "ro")
                       ,@(mount script "/build-shim.sh" "ro")
                       ,@(mount headers "/headers" "ro")
                       ,@(mount libs "/native-libs" "rw")
                       ,image
                       "bash"
                       "/build-shim.sh"
                       "/cpp"
                       "/headers"
                       "/native-libs"))]))

(define (files-under dir)
  (for/list ([path (in-directory dir)]
             #:when (file-exists? path))
    (path->string (find-relative-path dir path))))

(define (check-binaries! platform libs)
  (define names (files-under libs))
  (define shipped (map (lambda (name) (path->string (file-name-from-path name))) names))
  (define problems
    (append-map (lambda (name)
                  (binary-problems (inspect-binary (build-path libs name) name platform)
                                   platform
                                   shipped
                                   #:shim? (regexp-match? #rx"^libxgbcompat[.]" name)))
                names))
  (unless (null? problems)
    (raise-user-error 'gates (string-join problems "\n  " #:before-first "\n  "))))

;; Instantiating the raw layer checks the ABI version and resolves every export.
(define (check-exports! work libs)
  (define override (build-path work "override"))
  (make-directory* override)
  (make-file-or-directory-link libs (build-path override "lib"))
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (putenv "XGBOOST_NATIVE_LIB_PATH" (path->string override))
    (run "racket" (build-path repository "xgboost" "foreign" "raw.rkt"))))

(define (source-commit)
  (define (git . args)
    (apply output "git" "-C" repository args))
  (string-append (git "rev-parse" "HEAD")
                 (match (git "status" "--porcelain" "--" "cpp" "native" "scripts/release")
                   ["" ""]
                   [_ "-dirty"])))

(define (manifest pin platform version compiler libs)
  `((platform ,platform)
    (native-version ,version)
    (source-commit ,(source-commit))
    (compiler ,compiler)
    (image ,(pin-image pin))
    (upstream (version ,upstream-version)
              ,@(for/list ([d (in-list (cons header-download (pin-downloads pin)))])
                  `(,(download-url d) (sha256 ,(download-sha256 d)) (size ,(download-size d)))))
    (files ,@(for/list ([name (in-list (files-under libs))])
               (define path (build-path libs name))
               `(,name (sha256 ,(file-sha256 path)) (size ,(file-size path)))))))

;; The xgboost-version keeps a CUDA library of another XGBoost from being loaded.
(define (write-info! platform package)
  (define info (build-path package "info.rkt"))
  (copy-file (build-path (native-dir platform) "info.rkt") info)
  (call-with-output-file info
                         #:exists 'append
                         (lambda (out) (fprintf out "(define xgboost-version ~s)\n" upstream-version))))

(define (copy-sources! platform package)
  (define licenses (build-path package "licenses"))
  (make-directory* licenses)
  (write-info! platform package)
  (for ([name (in-list '("main.rkt" "NOTICE"))])
    (copy-file (build-path (native-dir platform) name) (build-path package name)))
  (copy-file (build-path repository "LICENSE") (build-path licenses "LICENSE"))
  (when (string-suffix? platform "-linux")
    (for ([name (in-list '("GPL-3.0.txt" "GCC-exception-3.1.txt"))])
      (copy-file (build-path repository "native" "licenses" name) (build-path licenses name)))))

(define (build! platform dist work)
  (define-values (version _xgboost-version) (check-versions))
  (define pin (platform-pin platform))
  (define name (string-append "xgboost-" platform))
  (define package (build-path work name))
  (define libs (build-path package "native-libs"))
  (define headers
    (build-path (place-members! header-download work package)
                (format "xgboost-~a" upstream-version)
                "cpp_src"
                "include"))
  (for ([d (in-list (pin-downloads pin))])
    (place-members! d work package))
  (define compiler (compile-shim! pin headers libs))
  (check-binaries! platform libs)
  (check-exports! work libs)
  (copy-sources! platform package)
  (define contents (manifest pin platform version compiler libs))
  (call-with-output-file (build-path package "manifest.rktd")
    (lambda (out) (pretty-write contents out)))
  (make-directory* dist)
  (for ([suffix (in-list '(".zip" ".zip.CHECKSUM"))])
    (delete-directory/files (build-path dist (string-append name suffix)) #:must-exist? #f))
  (run "raco" "pkg" "create" "--format" "zip" "--dest" dist package)
  (copy-file (build-path package "manifest.rktd")
             (build-path dist (string-append name ".manifest.rktd"))
             #t)
  (pretty-write contents)
  (printf "~a: ~a bytes\n" name (file-size (build-path dist (string-append name ".zip")))))

(module+ main
  (define platform (current-native-platform))
  (define dist
    (command-line #:program "build.rkt"
                  #:once-each
                  [("--platform") name "the platform to build for (default: this one)"
                                  (set! platform name)]
                  #:args (dist)
                  (path->complete-path dist)))
  (call-with-temporary-directory (lambda (work) (build! platform dist work))))
