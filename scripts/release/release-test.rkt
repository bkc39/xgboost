#lang racket/base

(module+ test
  (require (only-in rackunit check-equal? check-exn check-false check-not-exn check-true test-case)
           (only-in "gates.rkt" binary binary-problems leaked-paths version<=?)
           (only-in "pins.rkt" check-tag check-versions))

  (define shipped '("libxgbcompat.so" "libxgboost.so" "libgomp-a34b3233.so.1.0.0"))

  (define (shim #:machine [machine "Advanced Micro Devices X86-64"]
                #:needed [needed '("libxgboost.so" "libstdc++.so.6" "ld-linux-x86-64.so.2")]
                #:rpaths [rpaths '("$ORIGIN/xgboost/lib")]
                #:versions [versions '(("GLIBC" . "2.17") ("GLIBCXX" . "3.4.19"))]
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
                  '("shim needs GLIBC 2.34, above 2.17" "shim needs GLIBCXX 3.4.30, above 3.4.19"))
    (check-equal? (problems (shim #:leaks '("/home/builder")))
                  '("shim names the build path /home/builder"))
    (check-equal? (problems (shim #:size 20000000)) '("shim is 20000000 bytes, over 20000000")))

  (test-case "upstream's files keep their own rpath, and no other"
    (check-equal? (problems (shim #:rpaths '("$ORIGIN/../../xgboost.libs")) #:shim? #f) '())
    (check-equal? (problems (shim #:rpaths '("/usr/local/lib")) #:shim? #f)
                  '("shim has the rpath /usr/local/lib")))

  (test-case "versions compare by number"
    (check-true (version<=? "2.2.5" "2.17"))
    (check-true (version<=? "2.17" "2.17"))
    (check-true (version<=? "12.0" "12"))
    (check-false (version<=? "2.17.1" "2.17"))
    (check-false (version<=? "2.100" "2.17")))

  (test-case "build paths are found in a binary's bytes"
    (check-equal? (leaked-paths #"\0/nix/store/abc-gcc/lib\0/home/builder/x\0/usr/lib\0")
                  '("/nix/store/abc-gcc" "/home/builder")))

  (test-case "only the native version's tag drafts a release"
    (check-equal? (check-tag "v0.2" "0.2" "0.3") "v0.2")
    (check-equal? (check-tag "v0.3" "0.2" "0.3") "")
    (check-equal? (check-tag "" "0.2" "0.3") "")
    (check-exn #rx"v0.4 names neither" (lambda () (check-tag "v0.4" "0.2" "0.3"))))

  (test-case "the native packages carry xgboost's native-version"
    (check-not-exn check-versions)))
