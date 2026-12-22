#lang racket/base

(module+ test
  (require (only-in file/sha1 bytes->hex-string)
           (only-in file/zip zip)
           (only-in racket/file
                    delete-directory/files
                    display-to-file
                    file->bytes
                    file->string
                    make-parent-directory*
                    make-temporary-directory
                    write-to-file)
           (only-in racket/path file-name-from-path)
           (only-in racket/port with-output-to-string)
           (only-in racket/tcp tcp-accept tcp-addresses tcp-listen)
           (only-in rackunit
                    check-equal?
                    check-false
                    check-not-false
                    check-pred
                    check-regexp-match
                    test-case)
           (only-in threading ~>)
           (only-in "../private/cuda-fetch.rkt" connect-timeout fetch-cuda-library read-timeout)
           (only-in "../private/cuda-library.rkt"
                    cuda-dir
                    cuda-wheel
                    current-cuda-roots
                    current-cuda-wheel
                    load-cuda-library
                    locate-cuda-library
                    warn-of-bad-device
                    wheel-member)
           (only-in "../private/cuda-setup.rkt"
                    current-glibc
                    current-probe
                    fetch-now!
                    probe-driver
                    probe-timeout
                    setup-cuda!)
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
                    wrong-abi-message))

  (define library-path "xgboost/lib/libxgboost.so")
  (define contents (list (cons library-path "a CUDA library") (cons "xgboost.libs/libgomp.so" "gomp")))

  (define (put! text file)
    (make-parent-directory* file)
    (display-to-file text file #:exists 'truncate))

  (define (sha256 bytes)
    (bytes->hex-string (sha256-bytes bytes)))

  ;; The fixture also holds an unpinned member that climbs out of its directory.
  (define wheel-bytes
    (let ([dir (make-temporary-directory "xgboost-wheel-~a")])
      (define file (build-path dir "wheel.zip"))
      (parameterize ([current-directory dir])
        (for ([member (in-list (cons (cons "xx/evil" "evil") contents))])
          (put! (cdr member) (car member)))
        (zip file "xx" "xgboost" "xgboost.libs"))
      (begin0 (regexp-replace* #rx#"xx/evil" (file->bytes file) #"../evil")
              (delete-directory/files dir))))

  (define (fixture-wheel url)
    (cuda-wheel "3.0.5"
                url
                (sha256 wheel-bytes)
                (bytes-length wheel-bytes)
                (for/list ([member (in-list contents)])
                  (define bytes (string->bytes/utf-8 (cdr member)))
                  (wheel-member (car member) (sha256 bytes) (bytes-length bytes)))))

  (define ((answer bytes [status "200 OK"]) out)
    (fprintf out "HTTP/1.0 ~a\r\n\r\n" status)
    (write-bytes bytes out))

  (define ((stall-after bytes) out)
    ((answer bytes) out)
    (flush-output out)
    (sync never-evt))

  (define (call-with-server respond proc)
    (define custodian (make-custodian))
    (define requests (box 0))
    (define listener
      (parameterize ([current-custodian custodian])
        (tcp-listen 0 16 #t "127.0.0.1")))
    (define-values (_host port _peer _peer-port) (tcp-addresses listener #t))
    (define (serve)
      (define-values (in out) (tcp-accept listener))
      (thread (lambda ()
                (let skip ()
                  (unless (member (read-line in 'return-linefeed) (list "" eof))
                    (skip)))
                (set-box! requests (add1 (unbox requests)))
                (respond out)
                (close-output-port out)))
      (serve))
    (parameterize ([current-custodian custodian])
      (thread serve))
    (dynamic-wind
     void
     (lambda () (proc (format "http://127.0.0.1:~a/wheel.whl" port) (lambda () (unbox requests))))
     (lambda () (custodian-shutdown-all custodian))))

  (define (gpu)
    '(driver 13020 1))

  (define (call-with-machine proc
                             #:respond [respond (answer wheel-bytes)]
                             #:probe [probe gpu]
                             #:environment [environment '()])
    (define root (make-temporary-directory "xgboost-cuda-~a"))
    (define environment-variables (environment-variables-copy (current-environment-variables)))
    (for ([name (in-list '(#"PLT_PKG_BUILD_SERVICE" #"NIX_BUILD_TOP" #"IN_NIX_SHELL"))])
      (environment-variables-set! environment-variables name #f))
    (parameterize ([current-environment-variables environment-variables]
                   [current-native-platform "x86_64-linux"]
                   [current-cuda-roots (list root)]
                   [current-glibc (lambda () "2.31")]
                   [current-probe probe])
      (for ([variable (in-list (cons (cons "XGBOOST_DEVICE" "") environment))])
        (putenv (car variable) (cdr variable)))
      (dynamic-wind void
                    (lambda ()
                      (call-with-server respond
                                        (lambda (url requests)
                                          (parameterize ([current-cuda-wheel (fixture-wheel url)])
                                            (proc root requests)))))
                    (lambda () (delete-directory/files root)))))

  (define (said thunk)
    (define err (open-output-string))
    (define out
      (with-output-to-string (lambda ()
                               (parameterize ([current-error-port err])
                                 (thunk)))))
    (values out (get-output-string err)))

  (define (files-left root)
    (for/list ([path (in-directory root)]
               #:unless (regexp-match? #rx"[.]lock$" (path->string path))
               #:when (file-exists? path))
      path))

  (define (check-setup out-pattern
                       err-pattern
                       installed?
                       #:respond [respond (answer wheel-bytes)]
                       #:probe [probe gpu]
                       #:environment [environment '()])
    (call-with-machine (lambda (root _requests)
                         (define-values (out err) (said (lambda () (setup-cuda! #t #:root root))))
                         (check-regexp-match out-pattern out)
                         (check-regexp-match err-pattern err)
                         (check-equal? (and (locate-cuda-library) #t) installed?)
                         (unless installed?
                           (check-equal? (files-left root) '())))
                       #:respond respond
                       #:probe probe
                       #:environment environment))

  (define downloaded #px"^xgboost: downloading the CUDA library [^\n]*\nxgboost: installed [^\n]*\n$")
  (define silent #rx"^$")

  ;; One line, which says what works, what went wrong and how to try again.
  (define (failure reason)
    (pregexp (string-append "^xgboost: using the CPU library, because the CUDA one was not installed: [^\n]*"
                            reason
                            "[^\n]*; to try again, run `racket -l- xgboost/fetch-cuda`\n$")))

  (define (no-probe)
    (error "probed"))

  (test-case "a GPU brings the pinned files of the wheel, once"
    (call-with-machine
     (lambda (root requests)
       (define-values (out err) (said (lambda () (setup-cuda! #t #:root root))))
       (check-regexp-match downloaded out)
       (check-equal? err "")
       (define dir (cuda-dir root))
       (check-equal? (for/list ([member (in-list contents)])
                       (file->string (build-path dir (car member))))
                     (map cdr contents))
       (check-equal? (length (files-left root)) (length contents))
       (define-values (out-again err-again)
         (said (lambda ()
                 (parameterize ([current-probe no-probe])
                   (setup-cuda! #t #:root root)))))
       (check-equal? (list out-again err-again (requests)) '("" "" 1)))))

  (test-case "no usable GPU, no download"
    (for ([state (in-list '(none (driver 13020 0) (error 100) (error 34)))])
      (check-setup silent silent #f #:probe (lambda () state)))
    (for ([(state reason) (in-hash (hash '(driver 11040 1)
                                         "supports CUDA 11.4, but the library needs a driver for CUDA 12.0 [(]525.60.13[)]"
                                         '(error 803)
                                         "error 803"
                                         'timeout
                                         "did not answer within"
                                         'crashed
                                         "asking the NVIDIA driver"))])
      (check-setup silent (failure reason) #f #:probe (lambda () state)))
    (check-setup downloaded silent #t #:probe (lambda () '(driver 12000 1))))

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
    (parameterize ([connect-timeout 0.2])
      (check-setup downloading
                   (failure "did not answer within 0.2 s")
                   #f
                   #:respond (lambda (_out) (sync never-evt)))))

  (test-case "an unreachable server and an unwritable place take one line too"
    (call-with-machine (lambda (root _requests)
                         (define (fails-in place wheel reason)
                           (define-values (_out err)
                             (said (lambda ()
                                     (parameterize ([current-cuda-wheel wheel])
                                       (check-false (fetch-now! place))))))
                           (check-regexp-match (failure reason) err))
                         (define file (build-path root "file"))
                         (put! "" file)
                         (fails-in file (current-cuda-wheel) "xgboost-cuda")
                         (fails-in root (fixture-wheel "http://127.0.0.1:1/wheel.whl") "refused"))))

  (test-case "a fault in the probe or the directory does not fail the install"
    (check-setup silent (failure "probed") #f #:probe no-probe)
    (call-with-machine (lambda (_root requests)
                         (define-values (_out err) (said (lambda () (setup-cuda! #f #:root #f))))
                         (check-regexp-match (failure "build-path") err)
                         (check-equal? (requests) 0))))

  (test-case "each XGBOOST_DEVICE"
    (define (device value)
      (list (cons "XGBOOST_DEVICE" value)))
    (check-setup silent silent #f #:probe no-probe #:environment (device "cpu"))
    (check-setup downloaded silent #t #:probe no-probe #:environment (device "cuda"))
    (check-setup silent
                 (pregexp (string-append "^xgboost: XGBOOST_DEVICE is \"gpu\", but it can only be \"cpu\" or "
                                         "\"cuda\"; installed no CUDA library; to get it, run "
                                         "`racket -l- xgboost/fetch-cuda`\n$"))
                 #f
                 #:probe no-probe
                 #:environment (device "gpu")))

  (test-case "the package build server and Nix builds never probe or download"
    (for* ([device (in-list '("" "cuda" "gpu"))]
           [builder (in-list '("PLT_PKG_BUILD_SERVICE" "NIX_BUILD_TOP"))])
      (check-setup silent
                   silent
                   #f
                   #:probe no-probe
                   #:environment (list (cons "XGBOOST_DEVICE" device) (cons builder "1"))))
    (check-setup downloaded silent #t #:environment '(("NIX_BUILD_TOP" . "/tmp") ("IN_NIX_SHELL" . "impure"))))

  (test-case "a system the library cannot run on"
    (for ([glibc (in-list '("2.17" #f))]
          [reason (in-list '("this system has 2.17" "this system has another libc"))])
      (call-with-machine (lambda (root requests)
                           (define-values (_out err)
                             (parameterize ([current-glibc (lambda () glibc)])
                               (said (lambda () (setup-cuda! #t #:root root)))))
                           (check-regexp-match (failure reason) err)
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
       (define part (build-path root "xgboost-cuda" "3.0.5.part"))
       (define fetch
         (thread (lambda ()
                   (with-handlers ([exn:break? void])
                     (said (lambda () (fetch-cuda-library root)))))))
       (let wait ()
         (unless (and (positive? (requests)) (directory-exists? part))
           (sync/timeout 0.01 fetch)
           (wait)))
       (break-thread fetch)
       (check-not-false (sync/timeout 20 fetch))
       (check-equal? (files-left root) '())
       (check-false (directory-exists? part))
       (put! "left by a killed process" (build-path part "wheel.zip"))
       (check-false (locate-cuda-library))
       (set! stall? #f)
       (said (lambda () (fetch-cuda-library root)))
       (check-equal? (locate-cuda-library) (cuda-dir root))
       (check-equal? (length (files-left root)) (length contents)))))

  (test-case "of two concurrent installs one downloads"
    (call-with-machine (lambda (root requests)
                         (define dirs (make-channel))
                         (said (lambda ()
                                 (for ([_ (in-range 2)])
                                   (thread (lambda () (channel-put dirs (fetch-cuda-library root)))))
                                 (for ([_ (in-range 2)])
                                   (check-equal? (sync/timeout 30 dirs) (cuda-dir root)))))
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
                           (check-equal? (locate-cuda-library) (cuda-dir shared))))))

  (test-case "a damaged install is replaced"
    (call-with-machine (lambda (root requests)
                         (define library (build-path (cuda-dir root) library-path))
                         (define (setup)
                           (said (lambda () (setup-cuda! #t #:root root))))
                         (setup)
                         (put! "A CUDA library" library)
                         (setup)
                         (check-equal? (file->string library) "a CUDA library")
                         (put! "cut" library)
                         (check-false (locate-cuda-library))
                         (check-equal? (requests) 2))))

  (define (write-program! file #:language [language 'racket/base] . body)
    (define name
      (~> file file-name-from-path (path-replace-extension #"") path->string string->symbol))
    (make-parent-directory* file)
    (write-to-file `(module ,name ,language
                      ,@body)
                   file
                   #:exists 'truncate))

  (define (write-info! dir . body)
    (keyword-apply write-program! '(#:language) '(setup/infotab) (build-path dir "info.rkt") body))

  (define (write-package! root package-version)
    (write-program! (build-path root "main.rkt")
                    '(provide native-libs-dir) ;; noqa
                    `(define native-libs-dir ,(path->string (build-path root "native-libs")))) ;; noqa
    (write-info! root `(define version ,package-version)) ;; noqa
    (put! "shim" (build-path root "native-libs" library-file)))

  (define (call-with-package proc)
    (call-with-machine
     (lambda (root _requests)
       (define package (build-path root "collects" "xgboost-x86_64-linux"))
       (write-package! package "7.7")
       (proc root package (cons (build-path root "collects") (current-library-collection-paths))))
     #:environment '(("XGBOOST_NATIVE_LIB_PATH" . ""))))

  (test-case "a fetched library outranks the package, which still holds libxgbcompat"
    (call-with-package
     (lambda (root package collections)
       (define staged (build-path root "staged"))
       (define (problem native-version)
         (define xgboost (build-path root native-version))
         (write-info! xgboost `(define native-version ,native-version)) ;; noqa
         (native-library-problem (locate-native-library staged) xgboost))
       (parameterize ([current-library-collection-paths collections])
         (define (located)
           (locate-native-library staged))
         (check-pred packaged? (located))
         (said (lambda () (setup-cuda! #t #:root root)))
         (check-pred fetched? (located))
         (check-equal? (native-location-dir (located)) (cuda-dir root))
         (check-equal? (native-location-dir (fetched-package (located)))
                       (build-path package "native-libs"))
         (check-false (problem "7.7"))
         (check-regexp-match #rx"is version 7.7" (problem "8.8"))
         (for ([message (in-list (list (missing-export-message (located) 'xgb_new)
                                       (wrong-abi-message (located) 1 2)
                                       (unloadable-message (located) "cut short")))])
           (check-regexp-match #rx"found in: [^\n]*/xgboost-x86_64-linux/native-libs\n.*raco pkg update"
                               message))
         (putenv "XGBOOST_DEVICE" "cpu")
         (check-pred packaged? (located))
         (putenv "XGBOOST_DEVICE" "")
         (put! "staged" (build-path staged library-file))
         (check-pred staged? (located))))))

  (test-case "a program built with its library does not take a fetched one"
    (call-with-package
     (lambda (root package _collections)
       (said (lambda () (setup-cuda! #t #:root root)))
       (parameterize ([current-library-collection-links '()])
         (check-pred embedded?
                     (locate-native-library (build-path root "staged")
                                            (list (build-path package "main.rkt"))))))))

  (test-case "XGBOOST_DEVICE=cpu, another XGBoost and another platform do not load it"
    (call-with-machine
     (lambda (root _requests)
       (said (lambda () (setup-cuda! #t #:root root)))
       (check-equal? (locate-cuda-library) (cuda-dir root))
       (parameterize ([current-cuda-wheel (struct-copy cuda-wheel (current-cuda-wheel) [version "3.1.0"])])
         (check-false (locate-cuda-library)))
       (parameterize ([current-native-platform "aarch64-linux"])
         (check-false (locate-cuda-library)))
       (putenv "XGBOOST_DEVICE" "cpu")
       (check-false (locate-cuda-library)))))

  (test-case "a library that does not load takes one warning, not an exception"
    (call-with-machine
     (lambda (root _requests)
       (said (lambda () (setup-cuda! #t #:root root)))
       (define-values (_out err) (said (lambda () (load-cuda-library (cuda-dir root)))))
       (check-regexp-match
        #px"^xgboost: using the CPU library, because the CUDA one would not load: [^\n]*XGBOOST_DEVICE=cpu\n$"
        err))))

  (test-case "an unknown XGBOOST_DEVICE is ignored at load, aloud"
    (for ([device (in-list '("" "cpu" "cuda" "gpu"))]
          [warning (in-list
                    (list silent silent silent #px"^xgboost: XGBOOST_DEVICE is \"gpu\"[^\n]*; ignoring it\n$"))])
      (call-with-machine (lambda (_root _requests)
                           (define-values (_out err) (said warn-of-bad-device))
                           (check-regexp-match warning err))
                         #:environment (list (cons "XGBOOST_DEVICE" device)))))

  (test-case "the probe survives a driver that hangs or crashes"
    (define dir (make-temporary-directory "xgboost-probe-~a"))
    (define program (build-path dir "probe.rkt"))
    (define (probe body)
      (write-program! program body)
      (probe-driver #:program program))
    (dynamic-wind void
                  (lambda ()
                    (check-equal? (probe '(write '(driver 12080 2))) '(driver 12080 2))
                    (check-equal? (probe '(exit 139)) 'crashed)
                    (check-equal? (probe '(display "(driver")) 'crashed)
                    (parameterize ([probe-timeout 1])
                      (check-equal? (probe '(sync never-evt)) 'timeout)))
                  (lambda () (delete-directory/files dir)))))
