#lang racket/base

(module+ test
  (require (only-in racket/file
                    delete-directory/files
                    display-to-file
                    file->lines
                    file->string
                    make-temporary-directory)
           (only-in racket/match match match-define)
           (only-in racket/port open-output-nowhere)
           racket/runtime-path
           (only-in racket/system system*)
           (only-in rackunit
                    check-equal?
                    check-exn
                    check-false
                    check-not-exn
                    check-regexp-match
                    check-true
                    test-case)
           (only-in setup/getinfo get-info/full)
           (only-in "../../xgboost/private/cuda-wheel.rkt"
                    cuda-wheel
                    cuda-wheel-cuda
                    cuda-xgboost-version
                    current-cuda-wheels)
           (only-in "build.rkt" write-info!)
           (only-in "gates.rkt" binary binary-problems leaked-paths needed-versions version<=?)
           (only-in "pins.rkt" abi-problem check-tag check-versions repository))

  (define shipped '("libxgbcompat.so" "libxgboost.so.3" "libgomp-e985bcbb.so.1.0.0"))

  (define (shim #:machine [machine "Advanced Micro Devices X86-64"]
                #:needed [needed '("libxgboost.so.3" "libstdc++.so.6" "ld-linux-x86-64.so.2")]
                #:rpaths [rpaths '("$ORIGIN/xgboost/lib")]
                #:versions [versions '(("GLIBC" . "2.28") ("GLIBCXX" . "3.4.24"))]
                #:leaks [leaks '()]
                #:size [size 88904])
    (binary "shim" machine needed rpaths versions leaks size))

  (define (problems b #:shim? [shim? #t])
    (binary-problems b "x86_64-linux" shipped #:shim? shim?))

  (test-case "a clean shim passes, and each fault is named"
    (check-equal? (problems (shim)) '())
    (check-equal? (problems (shim #:machine "AArch64")) '("shim is built for AArch64"))
    (check-equal? (problems (shim #:needed '("libssl.so.3")))
                  '("shim needs libssl.so.3, which the package does not hold"))
    (check-equal? (problems (shim #:rpaths '("/nix/store/x/lib")))
                  '("shim has the rpath /nix/store/x/lib"))
    (check-equal? (problems (shim #:rpaths '())) '("shim has no rpath to libxgboost"))
    (check-equal? (problems (shim #:versions '(("GLIBC" . "2.34") ("GLIBCXX" . "3.4.30"))))
                  '("shim needs GLIBC 2.34, above 2.28" "shim needs GLIBCXX 3.4.30, above 3.4.24"))
    (check-equal? (problems (shim #:leaks '("/home/builder")))
                  '("shim names the build path /home/builder"))
    (check-equal? (problems (shim #:size 30000000)) '("shim is 30000000 bytes, over 30000000")))

  (test-case "upstream's files keep their own rpath, and no other"
    (check-equal? (problems (shim #:rpaths '("$ORIGIN/../../xgboost_cpu.libs")) #:shim? #f) '())
    (check-equal? (problems (shim #:rpaths '("/usr/local/lib")) #:shim? #f)
                  '("shim has the rpath /usr/local/lib")))

  (test-case "versions compare by number"
    (check-true (version<=? "2.2.5" "2.17"))
    (check-true (version<=? "2.17" "2.17"))
    (check-true (version<=? "12.0" "12"))
    (check-false (version<=? "2.17.1" "2.17"))
    (check-false (version<=? "2.100" "2.17")))

  (test-case "the versions a library defines are not versions it needs"
    (check-equal? (needed-versions (string-append "Version definition section '.gnu.version_d'\n"
                                                  "  Name: GLIBCXX_3.4.36\n"
                                                  "Version needs section '.gnu.version_r'\n"
                                                  "  Name: GLIBC_2.17  Name: GCC_4.3.0\n"))
                  '(("GLIBC" . "2.17") ("GCC" . "4.3.0")))
    (check-equal? (needed-versions "No version information found in this file.") '()))

  (test-case "build paths are found in a binary's bytes"
    (check-equal? (leaked-paths #"\0/nix/store/abc-gcc/lib\0/home/builder/x\0/usr/lib\0")
                  '("/nix/store/abc-gcc" "/home/builder")))

  (define (tag-plan . args)
    (call-with-values (lambda () (apply check-tag args)) list))

  (test-case "the native version's tag drafts a release, and xgboost's names the published one"
    (check-equal? (tag-plan "v0.2" "0.2" "0.3") '("v0.2" ""))
    (check-equal? (tag-plan "v0.3" "0.2" "0.3") '("" "v0.2"))
    (check-equal? (tag-plan "" "0.2" "0.3") '("" ""))
    (check-exn #rx"v0.4 names neither" (lambda () (check-tag "v0.4" "0.2" "0.3"))))

  (test-case "the native packages carry xgboost's native-version, and its ABI version"
    (check-not-exn check-versions))

  (test-case "an ABI version cannot change without native-version"
    (define history '((1 "0.2")))
    (check-false (abi-problem history 1 1 "0.2"))
    (check-false (abi-problem history 1 1 "0.3"))
    (check-false (abi-problem '((1 "0.2") (2 "0.10")) 2 2 "0.10"))
    (check-regexp-match #rx"XGB_ABI_VERSION is 2, but .* is 1" (abi-problem history 2 1 "0.2"))
    (check-regexp-match #rx"ends at ABI 1: add ABI 2" (abi-problem history 2 2 "0.2"))
    (check-regexp-match #rx"ABI 2 needs a native-version later than ABI 1's 0.2, not 0.2"
                        (abi-problem '((1 "0.2") (2 "0.2")) 2 2 "0.2"))
    (check-regexp-match #rx"ABI 2 ships in native-version 0.3, but native-version is 0.2"
                        (abi-problem '((1 "0.2") (2 "0.3")) 2 2 "0.2")))

  (define-runtime-path draft-script "draft.sh")
  (define-runtime-path fixtures "fixtures")
  (define-runtime-path workflow "../../.github/workflows/release.yml")

  (define (call-with-temporary-directory proc)
    (define dir (make-temporary-directory "xgboost-release-~a"))
    (dynamic-wind void (lambda () (proc dir)) (lambda () (delete-directory/files dir))))

  (define (bash settings . args)
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))]
                   [current-directory repository]
                   [current-error-port (open-output-nowhere)])
      (for ([setting (in-list settings)])
        (match-define (list name value) setting)
        (putenv name value))
      (apply system* (find-executable-path "bash") args)))

  (define plan-command
    (match (file->string workflow)
      [(pregexp #px"\n *run: (racket scripts/release/pins[.]rkt [^\n]*)" (list _ command)) command]))

  (define (run-plan tag dir)
    (define outputs (build-path dir "outputs"))
    (define passed? (bash `(("TAG" ,tag) ("GITHUB_OUTPUT" ,(path->string outputs))) "-ec" plan-command))
    (list passed? (file->string outputs)))

  (test-case "the workflow's plan step fails on a bad tag, and passes on a good one"
    (define-values (native _version) (check-versions))
    (define tag (string-append "v" native))
    (call-with-temporary-directory
     (lambda (dir) (check-equal? (run-plan "v0.0.0" dir) '(#f ""))))
    (call-with-temporary-directory
     (lambda (dir)
       (check-equal? (run-plan tag dir) (list #t (format "drafted=~a\npublished=\n" tag))))))

  (define (draft drafts)
    (call-with-temporary-directory
     (lambda (dir)
       (define log (build-path dir "log"))
       (define dist (build-path dir "dist"))
       (make-directory dist)
       (display-to-file "" (build-path dist "a.zip"))
       (define passed?
         (bash `(("PATH" ,(format "~a:~a" fixtures (getenv "PATH")))
                 ("GH_LOG" ,(path->string log))
                 ("GH_DRAFTS" ,drafts))
               draft-script
               "v0.2"
               dist))
       (match-define (list _ commands ...) (file->lines log))
       (cons passed?
             (for/list ([command (in-list commands)])
               (regexp-match #rx"^release [a-z]+ v0.2" command))))))

  (test-case "a second run of the draft job fills the first one's draft"
    (check-equal? (draft "") '(#t ("release create v0.2")))
    (check-equal? (draft "true") '(#t ("release upload v0.2"))))

  (test-case "a published release, and a tag with two drafts, are left alone"
    (check-equal? (draft "false") '(#f))
    (check-equal? (draft "true\ntrue") '(#f)))

  (test-case "a release build names its XGBoost, the CUDA library's"
    (for ([platform (in-list '("x86_64-linux" "aarch64-linux" "aarch64-macosx"))])
      (call-with-temporary-directory
       (lambda (dir)
         (write-info! platform dir)
         (define info (get-info/full dir))
         (check-equal? (info 'xgboost-version) (cuda-xgboost-version))
         (check-equal? (info 'collection) (string-append "xgboost-" platform))))))

  (test-case "each CUDA library is of the XGBoost the shim is built for"
    (define wheels (current-cuda-wheels))
    (for ([wheel (in-list wheels)])
      (define other (struct-copy cuda-wheel wheel [version "9.9.9"]))
      (define name (format "cuda-~a-wheel.rktd is for XGBoost 9.9.9, but the shim" (cuda-wheel-cuda wheel)))
      (parameterize ([current-cuda-wheels (cons other (remq wheel wheels))])
        (check-exn (regexp name) check-versions)))))
