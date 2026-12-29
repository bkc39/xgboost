#lang racket/base

(module+ test
  (require (only-in racket/file file->string)
           (only-in racket/match match-define)
           (only-in rackunit
                    check-equal?
                    check-exn
                    check-false
                    check-not-false
                    check-pred
                    check-regexp-match
                    check-true
                    test-case)
           (only-in "../private/cuda-fetch.rkt"
                    connect-timeout
                    download-timeout
                    fetch-cuda-library
                    read-timeout)
           (only-in "../private/cuda-library.rkt"
                    current-cuda-roots
                    load-cuda-library
                    locate-cuda-library
                    warn-of-bad-device)
           (only-in "../private/cuda-setup.rkt"
                    current-glibc
                    current-gpu-control
                    current-probe
                    fetch-cuda!
                    setup-cuda!)
           (only-in "../private/cuda-wheel.rkt" cuda-wheel current-cuda-wheels)
           (only-in "../private/native-library.rkt" load-native-library)
           (only-in "../private/native-location.rkt"
                    current-native-platform
                    embedded?
                    fetched-package
                    fetched?
                    library-file
                    locate-native-library
                    missing-export-message
                    native-library-problem
                    native-location-dir
                    packaged?
                    staged?
                    unloadable-message
                    wrong-abi-message)
           (only-in "cuda-machine.rkt"
                    answer
                    call-with-machine
                    contents
                    cuda13
                    cuda13-dir
                    fixture-wheels
                    library-path
                    machine-package
                    said
                    stall-after
                    wheel-bytes
                    write-info!)
           (only-in "fixtures.rkt" put!))

  (define (files-left root)
    (for/list ([path (in-directory root)]
               #:unless (regexp-match? #rx"[.]lock$" (path->string path))
               #:when (file-exists? path))
      path))

  (define (check-setup out-pattern
                       err-pattern
                       installed?
                       #:scheme [scheme "http"]
                       #:respond [respond (answer wheel-bytes)]
                       #:probe [probe (lambda () '(driver 13020 (86)))]
                       #:environment [environment '()])
    (call-with-machine (lambda (root _requests)
                         (define-values (out err) (said (lambda () (setup-cuda! #t #:root root))))
                         (check-regexp-match out-pattern out)
                         (check-regexp-match err-pattern err)
                         (check-equal? (and (locate-cuda-library) #t) installed?)
                         (unless installed?
                           (check-equal? (files-left root) '())))
                       #:scheme scheme
                       #:respond respond
                       #:probe probe
                       #:environment environment))

  (define downloaded #px"^xgboost: downloading the CUDA 13 library [^\n]*\nxgboost: installed [^\n]*\n$")
  (define silent #rx"^$")

  (define (refusal reason)
    (pregexp (string-append "^xgboost: installed no CUDA library: [^\n]*" reason "\n$")))

  (define (failure reason)
    (refusal (string-append reason "[^\n]*; to try again, run `racket -l- xgboost/fetch-cuda`")))

  (define (gpu-problem reason)
    (refusal (string-append reason ", then run `racket -l- xgboost/fetch-cuda`")))

  (define (no-probe)
    (error "probed"))

  (test-case "a GPU brings the pinned files of the wheel, once"
    (call-with-machine
     (lambda (root requests)
       (define-values (out err) (said (lambda () (setup-cuda! #t #:root root))))
       (check-regexp-match downloaded out)
       (check-equal? err "")
       (define dir (cuda13-dir root))
       (for ([member (in-list contents)])
         (match-define (list path text) member)
         (check-equal? (file->string (build-path dir path)) text))
       (check-equal? (length (files-left root)) (length contents))
       (define-values (out-again err-again)
         (said (lambda () (setup-cuda! #t #:root root))))
       (check-equal? (list out-again err-again (requests)) '("" "" 1)))))

  (test-case "no usable GPU, no download"
    (for ([state (in-list '(none (driver 13020 ()) (error 100 13020) (error 34 #f)))])
      (check-setup silent silent #f #:probe (lambda () state)))
    (for ([(state reason)
           (in-hash (hash '(driver 11040 (86))
                          "supports CUDA 11.4, but the library needs CUDA 12.0 [(]driver 525[)] or later: update the driver"
                          '(error 803 13020)
                          "the old one still runs [(]error 803[)]: reboot"
                          '(error 999 13020)
                          "error 999: see that `nvidia-smi` works"
                          'timeout
                          "did not answer within 20 s: see that `nvidia-smi` works"
                          'crashed
                          "asking the NVIDIA driver for its GPUs failed: see that `nvidia-smi` works"
                          '(driver #f (86))
                          "for its GPUs failed: .*"
                          '(driver 13020 (86 #f))
                          "for its GPUs failed: .*"
                          '(driver 12080 #f)
                          "for its GPUs failed: .*"
                          '(driver #f #f)
                          "for its GPUs failed: .*"))])
      (check-setup silent (gpu-problem reason) #f #:probe (lambda () state))))

  (test-case "a GPU this user cannot open takes one line, unless none is to be visible"
    (call-with-machine
     #:probe (lambda () '(error 100 13020))
     (lambda (root _requests)
       (define (setup-says)
         (define-values (_out err) (said (lambda () (setup-cuda! #t #:root root))))
         err)
       (put! "" (current-gpu-control))
       (check-equal? (setup-says) "")
       (file-or-directory-permissions (current-gpu-control) 0)
       (define root-user? (memq 'read (file-or-directory-permissions (current-gpu-control))))
       (unless root-user?
         (check-regexp-match (gpu-problem "cannot open the NVIDIA GPU [(].*nvidiactl[)]: get access to it")
                             (setup-says)))
       (putenv "CUDA_VISIBLE_DEVICES" "")
       (check-equal? (setup-says) ""))))

  (test-case "a failed download leaves nothing behind"
    (define half (subbytes wheel-bytes 0 (quotient (bytes-length wheel-bytes) 2)))
    (define tampered (bytes-append (subbytes wheel-bytes 1) #"x"))
    (define downloading #px"^xgboost: downloading [^\n]*\n$")
    (check-setup downloading (failure "has sha256 [0-9a-f]+, not") #f #:respond (answer tampered))
    (check-setup downloading (failure "has \\d+ bytes, not \\d+") #f #:respond (answer half))
    (check-setup downloading
                 (failure "has \\d+ bytes, not \\d+")
                 #f
                 #:respond (stall-after (bytes-append wheel-bytes (make-bytes 65536))))
    (check-setup downloading (failure "answered HTTP 404") #f #:respond (answer #"" "404 Not Found"))
    (parameterize ([read-timeout 0.2])
      (check-setup downloading (failure "sent nothing for 0.2 s") #f #:respond (stall-after half)))
    (parameterize ([download-timeout 0.5])
      (check-setup downloading
                   (failure "did not send the whole file within 0.5 s")
                   #f
                   #:respond (lambda (out)
                               ((answer #"") out)
                               (for ([byte (in-bytes wheel-bytes)])
                                 (write-byte byte out)
                                 (flush-output out)
                                 (sleep 0.02)))))
    (parameterize ([connect-timeout 0.2])
      (check-setup downloading
                   (failure "did not answer within 0.2 s")
                   #f
                   #:respond (lambda (_out) (sync never-evt)))))

  (test-case "a server whose certificate nobody vouches for is refused"
    (check-setup #rx"downloading" (failure "certificate verify failed") #f #:scheme "https"))

  (test-case "an unreachable server and an unwritable place take one line too"
    (call-with-machine (lambda (root _requests)
                         (define (fails-in place wheels reason)
                           (define-values (_out err)
                             (said (lambda ()
                                     (parameterize ([current-cuda-wheels wheels])
                                       (check-false (fetch-cuda! #:root place))))))
                           (check-regexp-match (failure reason) err))
                         (define file (build-path root "file"))
                         (put! "" file)
                         (fails-in file (current-cuda-wheels) "xgboost-cuda")
                         (fails-in root (fixture-wheels "http://127.0.0.1:1/wheel.whl") "refused"))))

  (test-case "a fault in the probe or the directory does not fail the install"
    (check-setup silent (failure "probed") #f #:probe no-probe)
    (call-with-machine (lambda (_root requests)
                         (define-values (_out err) (said (lambda () (setup-cuda! #f #:root #f))))
                         (check-regexp-match (failure "build-path") err)
                         (check-equal? (requests) 0))))

  (test-case "each XGBOOST_DEVICE"
    (define (device value)
      `(("XGBOOST_DEVICE" ,value)))
    (check-setup silent silent #f #:probe no-probe #:environment (device "cpu"))
    (check-setup downloaded silent #t #:environment (device "cuda"))
    (check-setup silent
                 (refusal (string-append "XGBOOST_DEVICE is \"gpu\", but it can only be \"cpu\", \"cuda\", "
                                         "\"cuda12\" or \"cuda13\"; "
                                         "to get it, run `racket -l- xgboost/fetch-cuda`"))
                 #f
                 #:probe no-probe
                 #:environment (device "gpu"))
    (call-with-machine (lambda (root _requests)
                         (define (setup-says)
                           (define-values (out err) (said (lambda () (setup-cuda! #t #:root root))))
                           (string-append out err))
                         (setup-says)
                         (putenv "XGBOOST_DEVICE" "gpu")
                         (check-equal? (setup-says) ""))))

  (test-case "the command says where the library is, and when it is not used"
    (call-with-machine (lambda (root _requests)
                         (define (fetch-says)
                           (define-values (out _err) (said (lambda () (fetch-cuda! #:root root))))
                           out)
                         (check-regexp-match #rx"the CUDA library is in [^\n]*/3.5.0-cuda13\n$" (fetch-says))
                         (putenv "XGBOOST_DEVICE" "cpu")
                         (check-regexp-match
                          #rx"^xgboost: the CUDA library is in [^\n]*\n[^\n]*not used while XGBOOST_DEVICE is \"cpu\"\n$"
                          (fetch-says)))))

  (test-case "the package build server and Nix builds never probe or download"
    (for* ([device (in-list '("" "cuda" "gpu"))]
           [builder (in-list '("PLT_PKG_BUILD_SERVICE" "NIX_BUILD_TOP"))])
      (check-setup silent
                   silent
                   #f
                   #:probe no-probe
                   #:environment `(("XGBOOST_DEVICE" ,device) (,builder "1"))))
    (check-setup downloaded silent #t #:environment '(("NIX_BUILD_TOP" "/tmp") ("IN_NIX_SHELL" "impure"))))

  (test-case "a system the library cannot run on"
    (for ([glibc (in-list '("2.27" #f))]
          [reason (in-list '("this system has 2.27" "this system has another libc"))])
      (call-with-machine (lambda (root requests)
                           (define-values (_out err)
                             (parameterize ([current-glibc (lambda () glibc)])
                               (said (lambda () (setup-cuda! #t #:root root)))))
                           (check-regexp-match
                            (refusal (string-append reason "; XGBOOST_DEVICE=cpu keeps the install from trying"))
                            err)
                           (check-equal? (requests) 0))))
    (call-with-machine (lambda (root requests)
                         (parameterize ([current-native-platform "aarch64-linux"]
                                        [current-probe no-probe])
                           (define-values (_out err) (said (lambda () (setup-cuda! #t #:root root))))
                           (check-equal? err "")
                           (putenv "XGBOOST_DEVICE" "cuda")
                           (define-values (_forced-out forced-err)
                             (said (lambda () (setup-cuda! #t #:root root))))
                           (check-regexp-match #rx"there is none for aarch64-linux, only for x86_64-linux\n$"
                                               forced-err)
                           (check-equal? (requests) 0)))))

  (test-case "an interrupted install leaves nothing behind, nor hinders the next"
    (define stall? #t)
    (call-with-machine
     #:respond (lambda (out)
                 ((if stall?
                      (stall-after #"PK")
                      (answer wheel-bytes))
                  out))
     (lambda (root requests)
       (define part (build-path root "xgboost-cuda" "3.5.0-cuda13.part"))
       (define fetch
         (thread (lambda ()
                   (with-handlers ([exn:break? void])
                     (said (lambda () (fetch-cuda-library root (cuda13))))))))
       (check-true (let wait ([tries 2000])
                     (or (and (positive? (requests)) (directory-exists? part))
                         (and (positive? tries)
                              (not (sync/timeout 0.01 fetch))
                              (wait (sub1 tries))))))
       (break-thread fetch)
       (check-not-false (sync/timeout 20 fetch))
       (check-equal? (files-left root) '())
       (check-false (directory-exists? part))
       (put! "left by a killed process" (build-path part "wheel.zip"))
       (check-false (locate-cuda-library))
       (set! stall? #f)
       (said (lambda () (fetch-cuda-library root (cuda13))))
       (check-equal? (locate-cuda-library) (cuda13-dir root))
       (check-equal? (length (files-left root)) (length contents)))))

  (test-case "of two concurrent installs one downloads"
    (call-with-machine (lambda (root requests)
                         (define dirs (make-channel))
                         (said (lambda ()
                                 (for ([_ (in-range 2)])
                                   (thread (lambda () (channel-put dirs (fetch-cuda-library root (cuda13))))))
                                 (for ([_ (in-range 2)])
                                   (check-equal? (sync/timeout 30 dirs) (cuda13-dir root)))))
                         (check-equal? (requests) 1))
                       #:respond (lambda (out)
                                   (sleep 0.3)
                                   ((answer wheel-bytes) out))))

  (test-case "an installation-wide package does not count on one user's copy"
    (call-with-machine (lambda (root requests)
                         (define shared (build-path root "share"))
                         (define (setup user-specific?)
                           (said (lambda () (setup-cuda! user-specific? #:root shared))))
                         (said (lambda () (setup-cuda! #t #:root root)))
                         (setup #t)
                         (check-equal? (requests) 1)
                         (setup #f)
                         (check-equal? (requests) 2)
                         (parameterize ([current-cuda-roots (list (build-path root "none") shared)])
                           (check-equal? (locate-cuda-library) (cuda13-dir shared))))))

  (test-case "a damaged install is replaced"
    (call-with-machine (lambda (root requests)
                         (define library (build-path (cuda13-dir root) library-path))
                         (define (setup)
                           (said (lambda () (setup-cuda! #t #:root root))))
                         (setup)
                         (put! "A CUDA library" library)
                         (setup)
                         (check-equal? (file->string library) "a CUDA library")
                         (put! "cut" library)
                         (check-false (locate-cuda-library))
                         (check-equal? (requests) 2))))

  (test-case "a fetched library outranks the package, which still holds libxgbcompat"
    (call-with-machine
     (lambda (root _requests)
       (define staged (build-path root "staged"))
       (define (located)
         (locate-native-library staged))
       (define (problem native-version)
         (define xgboost (build-path root native-version))
         (write-info! xgboost `(define native-version ,native-version)) ;; noqa
         (native-library-problem (located) xgboost))
       (check-pred packaged? (located))
       (said (lambda () (setup-cuda! #t #:root root)))
       (check-pred fetched? (located))
       (check-equal? (native-location-dir (located)) (cuda13-dir root))
       (check-equal? (native-location-dir (fetched-package (located)))
                     (build-path (machine-package root) "native-libs"))
       (check-false (problem "7.7"))
       (check-regexp-match #rx"is version 7.7" (problem "8.8"))
       (for ([message (in-list (list (missing-export-message (located) 'xgb_new)
                                     (wrong-abi-message (located) 1 2)))])
         (check-regexp-match #rx"found in: [^\n]*/xgboost-x86_64-linux/native-libs\n.*raco pkg update"
                             message))
       (check-regexp-match #rx"with the CUDA library in [^\n]*/3.5.0-cuda13; XGBOOST_DEVICE=cpu loads it without$"
                           (unloadable-message (located) "cut short"))
       (putenv "XGBOOST_DEVICE" "cpu")
       (check-pred packaged? (located))
       (putenv "XGBOOST_DEVICE" "")
       (put! "staged" (build-path staged library-file))
       (check-pred staged? (located)))))

  (test-case "a package without its libstdc++ is to be reinstalled"
    (call-with-machine
     (lambda (root _requests)
       (check-regexp-match #rx"reinstall it with `raco pkg remove --force xgboost-x86_64-linux`"
                           (unloadable-message (locate-native-library (build-path root "staged"))
                                               "libstdc++.so.6: No such file or directory")))))

  (test-case "a program built with its library does not take a fetched one"
    (call-with-machine
     (lambda (root _requests)
       (said (lambda () (setup-cuda! #t #:root root)))
       (define main (build-path (machine-package root) "main.rkt"))
       (parameterize ([current-library-collection-links '()]
                      [current-library-collection-paths '()])
         (check-pred embedded? (locate-native-library (build-path root "staged") (list main)))))))

  (test-case "a package of another XGBoost keeps the CUDA library out, and says so once"
    (for ([version (in-list '("3.0.5" #f))]
          [reason (in-list '("holds XGBoost 3.0.5" "does not say which one it holds"))])
      (define mismatch
        (string-append "it is XGBoost 3.5.0, but the package xgboost-x86_64-linux "
                       reason
                       "; update both with `raco pkg update xgboost xgboost-x86_64-linux`"))
      (call-with-machine
       #:xgboost-version version
       (lambda (root requests)
         (define (load-says)
           (define location (locate-native-library (build-path root "staged")))
           (check-pred packaged? location)
           (define-values (_out err)
             (said (lambda ()
                     (check-exn #rx"found but would not load"
                                (lambda () (load-native-library location root))))))
           err)
         (define-values (_out err) (said (lambda () (setup-cuda! #t #:root root))))
         (check-regexp-match (refusal mismatch) err)
         (check-equal? (requests) 0)
         (check-equal? (load-says) "")
         (said (lambda () (fetch-cuda-library root (cuda13))))
         (check-regexp-match
          (pregexp (string-append "^xgboost: not using the CUDA library: " mismatch ", or set XGBOOST_DEVICE=cpu\n$"))
          (load-says))
         (putenv "XGBOOST_DEVICE" "cpu")
         (check-equal? (load-says) "")))))

  (test-case "XGBOOST_DEVICE=cpu, another XGBoost and another platform do not load it"
    (call-with-machine
     (lambda (root _requests)
       (said (lambda () (setup-cuda! #t #:root root)))
       (check-equal? (locate-cuda-library) (cuda13-dir root))
       (parameterize ([current-cuda-wheels (for/list ([wheel (in-list (current-cuda-wheels))])
                                             (struct-copy cuda-wheel wheel [version "3.0.5"]))])
         (check-false (locate-cuda-library)))
       (parameterize ([current-native-platform "aarch64-linux"])
         (check-false (locate-cuda-library)))
       (putenv "XGBOOST_DEVICE" "cpu")
       (check-false (locate-cuda-library)))))

  (test-case "a library that does not load takes one warning, not an exception"
    (call-with-machine
     (lambda (root _requests)
       (said (lambda () (setup-cuda! #t #:root root)))
       (define-values (_out err)
         (said (lambda () (check-false (load-cuda-library (cuda13-dir root))))))
       (check-regexp-match
        (pregexp (string-append "^xgboost: using the CPU library, because the CUDA one would not load: [^\n]*"
                                "if its files are damaged, `racket -l- xgboost/fetch-cuda` replaces them; "
                                "XGBOOST_DEVICE=cpu keeps it from being tried\n$"))
        err))))

  (test-case "an unknown XGBOOST_DEVICE is ignored at load, aloud"
    (for ([device (in-list '("" "cpu" "cuda" "gpu"))]
          [warning (in-list
                    (list silent silent silent #px"^xgboost: XGBOOST_DEVICE is \"gpu\"[^\n]*; ignoring it\n$"))])
      (call-with-machine (lambda (_root _requests)
                           (define-values (_out err) (said warn-of-bad-device))
                           (check-regexp-match warning err))
                         #:environment `(("XGBOOST_DEVICE" ,device))))))
