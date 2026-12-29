#lang racket/base

(module+ test
  (require (only-in racket/file file->string make-directory*)
           (only-in racket/match match match-define)
           (only-in rackunit
                    check-equal?
                    check-exn
                    check-false
                    check-regexp-match
                    test-case
                    with-check-info)
           (only-in "../private/cuda-library.rkt"
                    current-cuda-roots
                    current-driver-version
                    locate-cuda-library)
           (only-in "../private/cuda-setup.rkt" current-probe fetch-cuda! setup-cuda!)
           (only-in "../private/install-xgboost-native.rkt" pre-installer)
           (only-in "../private/native-library.rkt" load-native-library)
           (only-in "../private/native-location.rkt" library-file locate-native-library)
           (only-in "cuda-machine.rkt"
                    call-with-machine
                    cuda12-dir
                    cuda13-dir
                    library-path
                    said
                    write-info!)
           (only-in "fixtures.rkt" put!))

  (define ((answers state))
    state)

  (define (gpus version . capabilities)
    (answers (list 'driver version capabilities)))

  (define (no-probe)
    (error "probed"))

  (define silent #rx"^$")
  (define fetch-command "`racket -l- xgboost/fetch-cuda`")

  (define (line text)
    (regexp (string-append "^xgboost: " (regexp-quote text) "\n$")))

  (define (installed root)
    (for/list ([dir (in-list (list (cuda12-dir root) (cuda13-dir root)))]
               [cuda (in-list '(12 13))]
               #:when (directory-exists? dir))
      cuda))

  (define (setup-says root [user-specific? #t])
    (define-values (_out err) (said (lambda () (setup-cuda! user-specific? #:root root))))
    err)

  (define (fetch-says root)
    (define-values (out _err) (said (lambda () (fetch-cuda! #:root root))))
    out)

  ;; What a program says, for its false native package never loads.
  (define (load-says root)
    (define location (locate-native-library (build-path root "staged")))
    (define-values (_out err)
      (said (lambda ()
              (check-exn #rx"found but would not load"
                         (lambda () (load-native-library location root))))))
    err)

  (define (check-choice probe cudas pattern [device ""])
    (with-check-info (['machine (if (eq? probe no-probe) 'unasked (probe))] ['device device])
      (call-with-machine #:probe probe
                         #:environment `(("XGBOOST_DEVICE" ,device))
                         (lambda (root _requests)
                           (check-regexp-match pattern (setup-says root))
                           (check-equal? (installed root) cudas)))))

  (define (too-old-gpus capabilities)
    (line (format (string-append "installed no CUDA library: it needs a GPU of compute capability 7.0 or "
                                 "later, but this machine has ~a: train on the CPU; "
                                 "XGBOOST_DEVICE=cpu ends this message")
                  capabilities)))

  (define old-driver "the NVIDIA driver supports CUDA 11.4, but the library needs CUDA 12.0 (driver 525) or later: update the driver")

  (test-case "the driver and the GPU decide between the CUDA libraries"
    (check-choice (gpus 13020 86) '(13) silent)
    (check-choice (gpus 13000 75) '(13) silent)
    (check-choice (gpus 13000 120) '(13) silent)
    (check-choice (gpus 12090 86) '(12) silent)
    (check-choice (gpus 12000 120) '(12) silent)
    (check-choice (gpus 12000 70) '(12) silent)
    (check-choice (gpus 13000 70) '(12) silent)
    (check-choice (gpus 13000 72) '(12) silent))

  (test-case "no CUDA library fits, and a line says why"
    (check-choice (gpus 13020 61) '() (too-old-gpus "6.1"))
    (check-choice (gpus 12080 61 52) '() (too-old-gpus "6.1, 5.2"))
    (check-choice (gpus 11040 61) '() (too-old-gpus "6.1"))
    (check-choice (gpus 11040 86)
                  '()
                  (line (string-append "installed no CUDA library: " old-driver ", then run " fetch-command))))

  (test-case "of several GPUs the oldest that is usable decides"
    (check-choice (gpus 13020 86 70) '(12) silent)
    (check-choice (gpus 13020 70 86) '(12) silent)
    (check-choice (gpus 13020 86 61) '(13) silent)
    (check-choice (gpus 12080 86 61) '(12) silent))

  (test-case "a first GPU that is too old is not to be trained on"
    (define (first-too-old capability usable)
      (line (format (string-append "the device \"cuda\" is GPU 0, of compute capability ~a, and the library "
                                   "needs 7.0 or later: train on \"cuda:~a\"")
                    capability
                    usable)))
    (check-choice (gpus 13020 61 86) '(13) (first-too-old "6.1" 1))
    (check-choice (gpus 13020 52 61 70) '(12) (first-too-old "5.2" 2))
    (call-with-machine #:probe (gpus 13020 61 86)
                       (lambda (root _requests)
                         (setup-says root)
                         (check-equal? (setup-says root) ""))))

  (define (not-yet reason)
    (line (string-append "this machine cannot use the CUDA library yet: " reason)))

  (define no-answer "the NVIDIA driver did not answer within 20 s: see that `nvidia-smi` works")

  (test-case "XGBOOST_DEVICE names a library, or asks for one in any case"
    (check-choice no-probe '(12) silent "cuda12")
    (check-choice no-probe '(13) silent "cuda13")
    (check-choice (gpus 13020 86) '(13) silent "cuda")
    (check-choice (gpus 12080 86) '(12) silent "cuda")
    (check-choice (answers 'none) '(12) silent "cuda")
    (check-choice (gpus 11040 86) '(12) (not-yet old-driver) "cuda")
    (check-choice (answers 'timeout) '(12) (not-yet no-answer) "cuda")
    (check-choice no-probe '() silent "cpu"))

  (test-case "the command chooses as setup does, and needs no GPU"
    (for ([case (in-list `((,(gpus 13020 86) "" (13)) (,(gpus 12080 86) "" (12))
                                                      (,(gpus 13020 70) "cpu" (12))
                                                      (,(answers 'none) "" (12))
                                                      (,no-probe "cuda12" (12))
                                                      (,no-probe "cuda13" (13))))])
      (match-define (list probe device cudas) case)
      (call-with-machine #:probe probe
                         #:environment `(("XGBOOST_DEVICE" ,device))
                         (lambda (root _requests)
                           (check-regexp-match #rx"the CUDA library is in " (fetch-says root))
                           (check-equal? (installed root) cudas)))))

  (test-case "the command ignores an unknown XGBOOST_DEVICE aloud"
    (call-with-machine
     #:environment '(("XGBOOST_DEVICE" "cuda14"))
     (lambda (root _requests)
       (define-values (_out err) (said (lambda () (fetch-cuda! #:root root))))
       (check-regexp-match #rx"^xgboost: XGBOOST_DEVICE is \"cuda14\"[^\n]*; ignoring it\n$" err)
       (check-equal? (installed root) '(13)))))

  (test-case "a library that works is kept, whatever else fits"
    (call-with-machine #:probe (gpus 12080 86)
                       (lambda (root requests)
                         (setup-says root)
                         (for ([probe (in-list (list (gpus 13020 86) (gpus 13020 120) (answers 'none)))])
                           (parameterize ([current-probe probe])
                             (check-equal? (setup-says root) "")
                             (fetch-says root)))
                         (check-equal? (installed root) '(12))
                         (check-equal? (requests) 1))))

  (test-case "another driver or GPU brings the library that works with it"
    (for ([changed (in-list (list (gpus 12080 86) (gpus 13020 70) (gpus 13020 86 70)))]
          [version (in-list '(12080 13020 13020))])
      (call-with-machine
       (lambda (root requests)
         (setup-says root)
         (check-equal? (installed root) '(13))
         (parameterize ([current-probe changed]
                        [current-driver-version (answers version)])
           (setup-says root)
           (check-equal? (installed root) '(12 13))
           (check-equal? (locate-cuda-library) (cuda12-dir root))
           (setup-says root)
           (check-equal? (requests) 2))))))

  (test-case "a damaged library is replaced by the same one"
    (call-with-machine #:probe (gpus 12080 86)
                       (lambda (root _requests)
                         (setup-says root)
                         (define library (build-path (cuda12-dir root) library-path))
                         (put! "A CUDA library" library)
                         (parameterize ([current-probe (gpus 13020 86)])
                           (setup-says root)
                           (check-equal? (file->string library) "a CUDA library")
                           (check-equal? (installed root) '(12))))))

  (define (with-device device proc)
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (putenv "XGBOOST_DEVICE" device)
      (proc)))

  (define (install! root . devices)
    (for ([device (in-list devices)])
      (with-device device (lambda () (setup-says root)))))

  (define tried #rx"^xgboost: using the CPU library, because the CUDA one would not load")

  (define (unused reason)
    (line (string-append "using the CPU library: " reason)))

  (define (needs-newer cuda driver supported remedy)
    (unused (format (string-append "the CUDA ~a one needs NVIDIA driver ~a or later, but this driver "
                                   "supports CUDA ~a: ~a, or set XGBOOST_DEVICE=cpu")
                    cuda
                    driver
                    supported
                    remedy)))

  (define another (format "run ~a for one that fits" fetch-command))

  (test-case "what a program says to run brings the library that its driver can run, though no GPU answers"
    (for ([state (in-list '((driver 12090 ()) (error 100 12090) (error 999 12090) (error 999 #f)
                                              (driver #f #f)
                                              none
                                              timeout
                                              crashed))])
      (with-check-info (['state state])
        (call-with-machine
         #:probe (answers state)
         (lambda (root _requests)
           (install! root "cuda13")
           (parameterize ([current-driver-version (answers 12090)])
             (check-regexp-match (needs-newer 13 580 "12.9" another) (load-says root))
             (check-regexp-match (regexp-quote (path->string (cuda12-dir root))) (fetch-says root))
             (check-equal? (installed root) '(12 13))
             (check-equal? (locate-cuda-library) (cuda12-dir root))
             (check-regexp-match tried (load-says root))))))))

  (test-case "XGBOOST_DEVICE=cuda adds CUDA 12 where no GPU answers and the driver is too old for CUDA 13"
    (for ([state (in-list '((driver 12090 ()) (error 100 12090) (driver 13020 ())
                                              (error 100 13020)
                                              none))]
          [cudas (in-list '((12 13) (12 13) (13) (13) (13)))])
      (with-check-info (['state state])
        (call-with-machine #:probe (answers state)
                           (lambda (root _requests)
                             (install! root "cuda13")
                             (with-device "cuda" (lambda () (check-equal? (setup-says root) "")))
                             (check-equal? (installed root) cudas))))))

  (test-case "where the driver does not answer, the library is kept, and a line says why setup took so long"
    (call-with-machine #:probe (answers 'timeout)
                       (lambda (root requests)
                         (install! root "cuda13")
                         (check-regexp-match (line no-answer) (setup-says root))
                         (check-regexp-match #rx"/3.5.0-cuda13\n$" (fetch-says root))
                         (check-equal? (requests) 1))))

  (test-case "setup says that programs still load a library which no GPU can use"
    (call-with-machine
     (lambda (root _requests)
       (for ([device (in-list '("cuda13" "cuda12"))]
             [dir (in-list (list (cuda13-dir root) (cuda12-dir root)))])
         (install! root device)
         (parameterize ([current-probe (gpus 13020 61)])
           (check-equal? (locate-cuda-library) dir)
           (check-equal? (setup-says root)
                         (format (string-append
                                  "xgboost: the CUDA library in ~a is of no use here: it needs a GPU of compute "
                                  "capability 7.0 or later, but this machine has 6.1: train on the CPU; programs "
                                  "still load it, until you delete it or set XGBOOST_DEVICE=cpu\n")
                                 dir))))
       (parameterize ([current-probe (gpus 11040 61)])
         (check-regexp-match (too-old-gpus "6.1") (setup-says root))))))

  (test-case "a program loads the library that its driver can run, or says why not"
    (call-with-machine
     (lambda (root _requests)
       (define (check-load version dir pattern)
         (parameterize ([current-driver-version (answers version)])
           (check-equal? (locate-cuda-library) dir)
           (check-regexp-match pattern (load-says root))))
       (install! root "cuda13")
       (check-load 13000 (cuda13-dir root) tried)
       (check-load #f (cuda13-dir root) tried)
       (check-load 12090 #f (needs-newer 13 580 "12.9" another))
       (check-load 11040 #f (needs-newer 13 580 "11.4" "update the driver"))
       (install! root "cuda12")
       (check-load 13020 (cuda12-dir root) tried)
       (check-load 12000 (cuda12-dir root) tried)
       (check-load 11040 #f (needs-newer 12 525 "11.4" "update the driver"))
       (with-device "cuda13"
                    (lambda ()
                      (check-load 13020 (cuda13-dir root) tried)
                      (check-load 12090 #f (needs-newer 13 580 "12.9" "update the driver"))))
       (with-device "cpu" (lambda () (check-load 11040 #f #rx"^$"))))))

  (test-case "a program that asks for a library which is not there says how to get it"
    (call-with-machine
     (lambda (root _requests)
       (check-equal? (load-says root) "")
       (install! root "cuda12")
       (with-device
        "cuda13"
        (lambda ()
          (check-false (locate-cuda-library))
          (check-regexp-match
           (unused (string-append "XGBOOST_DEVICE is \"cuda13\", but that library is not installed: "
                                  "run `XGBOOST_DEVICE=cuda13 racket -l- xgboost/fetch-cuda`"))
           (load-says root)))))))

  (test-case "the driver is asked only where there is a library to load"
    (call-with-machine
     (lambda (root _requests)
       (parameterize ([current-driver-version no-probe])
         (check-false (locate-cuda-library))
         (install! root "cuda13")
         (check-exn #rx"probed" locate-cuda-library)
         (with-device "cpu" (lambda () (check-false (locate-cuda-library))))))))

  (test-case "setup does not load the driver into its own process"
    (define (check-unasked root pattern)
      (define asked? #f)
      (parameterize ([current-driver-version (lambda ()
                                               (set! asked? #t)
                                               13020)])
        (check-regexp-match pattern (setup-says root))
        (check-false asked?)))
    (for* ([(state pattern)
            (in-hash (hash '(driver 13020 (86)) silent 'none silent 'timeout (regexp no-answer)))]
           [device (in-list '("" "cuda" "cuda13" "gpu"))]
           [installed? (in-list '(#t #f))])
      (with-check-info (['state state] ['device device] ['installed? installed?])
        (call-with-machine #:probe (answers state)
                           (lambda (root _requests)
                             (when installed?
                               (install! root "cuda13"))
                             (with-device device
                                          (lambda ()
                                            (check-unasked root
                                                           (match device
                                                             ["cuda13" silent]
                                                             ["gpu" #rx""]
                                                             [_ pattern])))))))))

  (test-case "the pre-installer does not load the driver to find the library"
    (call-with-machine
     (lambda (root _requests)
       (install! root "cuda13")
       (define xgboost (build-path root "xgboost"))
       (write-info! xgboost '(define native-version "7.7")) ;; noqa
       ;; It keeps the pre-installer off the real addon directory.
       (putenv "PLT_PKG_BUILD_SERVICE" "1")
       (parameterize ([current-driver-version no-probe])
         (define-values (out err) (said (lambda () (pre-installer root xgboost #t))))
         (check-equal? (list out err) '("" ""))))))

  (test-case "the pre-installer does not load the driver to check a staged library"
    (call-with-machine
     (lambda (root _requests)
       (install! root "cuda13")
       (define xgboost (build-path root "xgboost"))
       (write-info! xgboost '(define native-version "7.7")) ;; noqa
       (put! "not a library" (build-path xgboost "native-libs" library-file))
       (parameterize ([current-driver-version no-probe])
         (define-values (_out err) (said (lambda () (pre-installer root xgboost #t))))
         (check-regexp-match #rx"found but would not load" err)
         (check-false (regexp-match? #rx"probed" err) err)))))

  (test-case "the command says when a program will not take what it fetched"
    (call-with-machine
     (lambda (root _requests)
       (define only-there #rx"\nxgboost: it is used only where XGBOOST_DEVICE is \"cuda13\"\n$")
       (define (fetch-13-says)
         (putenv "XGBOOST_DEVICE" "cuda13")
         (fetch-says root))
       (check-false (regexp-match? only-there (fetch-13-says)))
       (install! root "cuda12")
       (check-regexp-match only-there (fetch-13-says)))))

  (test-case "the command says that the driver is too old for the library it was told to fetch"
    (call-with-machine
     #:environment '(("XGBOOST_DEVICE" "cuda13"))
     (lambda (root _requests)
       (parameterize ([current-driver-version (answers 12080)])
         (define-values (_out err) (said (lambda () (fetch-cuda! #:root root))))
         (check-regexp-match
          #rx"^xgboost: programs use the CPU library: the CUDA 13 one needs [^\n]*: update the driver,"
          err)))))

  (define (call-with-installation proc #:probe [probe (gpus 13020 86)])
    (call-with-machine #:probe probe
                       (lambda (root requests)
                         (define shared (build-path root "share"))
                         (make-directory* shared)
                         (parameterize ([current-cuda-roots (list root shared)])
                           (proc root shared requests)))))

  (define (damage! dir)
    (put! "A CUDA library" (build-path dir library-path)))

  (test-case "a user's command takes the installation's library, if it is intact and fits"
    (for* ([device (in-list '("" "cuda12" "cuda13"))]
           [dir (in-list (list cuda12-dir cuda13-dir))]
           #:unless (and (equal? device "cuda12") (eq? dir cuda13-dir))
           #:unless (and (equal? device "cuda13") (eq? dir cuda12-dir)))
      (call-with-installation
       (lambda (root shared requests)
         (install! shared (if (eq? dir cuda12-dir) "cuda12" "cuda13"))
         (with-device device
                      (lambda ()
                        (check-equal? (fetch-says root)
                                      (format "xgboost: the CUDA library is in ~a\n" (dir shared)))))
         (check-equal? (installed root) '())
         (check-equal? (requests) 1)))))

  (test-case "a user's command makes up for the installation's library"
    (call-with-installation (lambda (root shared _requests)
                              (install! shared "cuda12")
                              (damage! (cuda12-dir shared))
                              (fetch-says root)
                              (check-equal? (installed root) '(12))
                              (check-equal? (locate-cuda-library) (cuda12-dir root))))
    (call-with-installation #:probe (gpus 12080 86)
                            (lambda (root shared _requests)
                              (install! shared "cuda13")
                              (parameterize ([current-driver-version (answers 12080)])
                                (fetch-says root)
                                (check-equal? (installed root) '(12))
                                (check-equal? (locate-cuda-library) (cuda12-dir root))))))

  (test-case "a user's damaged library is replaced, though the installation's is intact"
    (for ([obtain! (in-list (list setup-says fetch-says))])
      (call-with-installation (lambda (root shared _requests)
                                (install! root "cuda13")
                                (damage! (cuda13-dir root))
                                (install! shared "cuda13")
                                (define library (build-path (cuda13-dir root) library-path))
                                (check-equal? (locate-cuda-library) (cuda13-dir root))
                                (obtain! root)
                                (check-equal? (file->string library) "a CUDA library")))))

  (test-case "the CUDA 12 library of the installation goes before a user's CUDA 13 one"
    (call-with-installation #:probe (gpus 13020 70)
                            (lambda (root shared requests)
                              (install! root "cuda13")
                              (install! shared "cuda12")
                              (check-equal? (setup-says root) "")
                              (check-equal? (requests) 2)
                              (check-equal? (locate-cuda-library) (cuda12-dir shared)))))

  (test-case "setup tells once of a library that another version left, and keeps it"
    (call-with-machine
     #:environment '(("XGBOOST_DEVICE" "cpu"))
     (lambda (root _requests)
       (define old (build-path root "xgboost-cuda" "3.0.5"))
       (define library (build-path old library-path))
       (put! "old" library)
       (put! "" (build-path root "xgboost-cuda" "3.0.5.lock"))
       (put! "" (build-path root "xgboost-cuda" "3.5.0-cuda12.part" "wheel.zip"))
       (putenv "PLT_PKG_BUILD_SERVICE" "1")
       (define (setup-tells)
         (define-values (out err) (said (lambda () (setup-cuda! #t #:root root))))
         (check-equal? err "")
         out)
       (check-equal? (setup-tells) "")
       (environment-variables-set! (current-environment-variables) #"PLT_PKG_BUILD_SERVICE" #f)
       (check-equal? (setup-tells)
                     (format (string-append "xgboost: ~a holds the CUDA library of another version of xgboost: "
                                            "you can delete it, unless another Racket uses that version\n")
                             old))
       (check-equal? (setup-tells) "")
       (check-equal? (file->string library) "old")))))
