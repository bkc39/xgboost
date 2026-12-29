#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           racket/runtime-path
           (only-in rackunit check-equal? check-false check-regexp-match check-true test-case)
           (only-in "../private/cuda-setup.rkt" probe-driver probe-timeout setup-cuda!)
           (only-in "../private/native-location.rkt" library-file)
           (only-in "cuda-machine.rkt" call-with-machine library-path said)
           (only-in "fixtures.rkt"
                    call-with-temporary-directory
                    compile-stub!
                    put!
                    stubs?
                    write-program!))

  (define-runtime-path native-library "../private/native-library.rkt")
  (define-runtime-path native-location "../private/native-location.rkt")

  (define (probe-with dir . body)
    (define program (build-path dir "probe.rkt"))
    (apply write-program! program body)
    (probe-driver #:program program))

  (define (call-with-environment settings proc)
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (environment-variables-set! (current-environment-variables) #"LD_LIBRARY_PATH" #f)
      (for ([setting (in-list settings)])
        (match-define (list name path) setting)
        (putenv name (path->string path)))
      (proc)))

  (test-case "the probe survives a driver that hangs or crashes"
    (call-with-temporary-directory (lambda (dir)
                                     (check-equal? (probe-with dir '(write '(driver 12080 (86 70))))
                                                   '(driver 12080 (86 70)))
                                     (check-equal? (probe-with dir '(exit 139)) 'crashed)
                                     (check-equal? (probe-with dir '(display "(driver")) 'crashed)
                                     (parameterize ([probe-timeout 1])
                                       (check-equal? (probe-with dir '(sync never-evt)) 'timeout)))))

  (test-case "the time limit covers reading an answer whose end never comes"
    (define sleep-program (find-executable-path "sleep"))
    (call-with-temporary-directory
     (lambda (dir)
       (parameterize ([probe-timeout 5])
         (check-equal? (probe-with dir
                                   `(let ([sleeper ,(path->string sleep-program)])
                                      (subprocess (current-output-port) #f #f sleeper "20")
                                      (write 'none)))
                       'timeout)))))

  (unless stubs?
    (displayln "cuda-driver-test: skipping the stub libraries, which need Linux and cc"))

  ;; Loads a libxgbcompat that is no library, in a process of its own.
  (define (load-with cuda-dir dir)
    (define libs (build-path dir "libs"))
    (put! "no library" (build-path libs library-file))
    (put! "no library" (build-path libs "fallback" "libstdc++.so.6"))
    (probe-with dir
                `(require (file ,(path->string native-library))
                          (file ,(path->string native-location)))
                `(define package
                   (packaged (string->path ,(path->string libs)) #f "1" "3.5.0")) ;; noqa
                `(define location (fetched (string->path ,(path->string cuda-dir)) package)) ;; noqa
                `(write (with-handlers ([exn:fail? exn-message])
                          (load-native-library location (string->path ,(path->string dir)))))))

  (when stubs?
    (test-case "neither the probe nor the load takes a library of the current directory"
      (call-with-temporary-directory
       (lambda (dir)
         (define planted (build-path dir "planted"))
         (define mark (build-path dir "mark"))
         (for ([name (in-list
                      '("libcuda.so.1" "libcuda.so" "libcuda" "libstdc++.so.6" "libstdc++.so"))])
           (compile-stub! (build-path planted name) "-DVERSION=99990"))
         (call-with-environment `(("STUB_MARK" ,mark))
                                (lambda ()
                                  (parameterize ([current-directory planted])
                                    (probe-driver)
                                    (check-false (file-exists? mark))
                                    (check-regexp-match #rx"found but would not load"
                                                        (load-with (build-path dir "cuda") dir))
                                    (check-false (file-exists? mark)))))
         (call-with-environment `(("STUB_MARK" ,mark) ("LD_LIBRARY_PATH" ,planted))
                                (lambda ()
                                  (check-equal? (probe-driver) '(driver 99990 (86)))
                                  (check-true (file-exists? mark)))))))

    (test-case "what a real libcuda answers decides the install"
      (for ([case (in-list '((() (driver 12080 (86))
                                 #rx"^xgboost: installed no CUDA library: download: ")
                             (("-DCOUNT=3" "-DMAJOR=12" "-DMINOR=0")
                              (driver 12080 (120 86 86))
                              #rx"^xgboost: installed no CUDA library: download: ")
                             (("-DMAJOR=6" "-DMINOR=1") (driver 12080 (61))
                                                        #rx"compute capability 7.0 .*has 6.1: ")
                             (("-DATTRIBUTE=1") (driver 12080 (#f)) #rx"for its GPUs failed")
                             (("-DCOUNT=0") (driver 12080 ()) #rx"^$")
                             (("-DINIT=100") (error 100 12080) #rx"^$")
                             (("-DINIT=34" "-DQUERY=34") (error 34 #f) #rx"^$")
                             (("-DVERSION=11040") (driver 11040 (86))
                                                  #rx"supports CUDA 11.4, .*update the driver")
                             (("-DINIT=803") (error 803 12080) #rx"reboot")
                             (("-DQUERY=1") (driver #f (86)) #rx"for its GPUs failed")))])
        (match-define (list flags state pattern) case)
        (call-with-temporary-directory
         (lambda (dir)
           (apply compile-stub! (build-path dir "libcuda.so.1") flags)
           (call-with-environment
            `(("LD_LIBRARY_PATH" ,dir))
            (lambda ()
              (check-equal? (probe-driver) state)
              (call-with-machine
               (lambda (root _requests)
                 (define-values (_out err) (said (lambda () (setup-cuda! #t #:root root))))
                 (check-regexp-match pattern err))
               #:respond (lambda (out) (display "HTTP/1.0 404 Not Found\r\n\r\n" out))
               #:probe probe-driver)))))))

    (test-case "a libxgbcompat that fails beside the CUDA library names the way around it"
      (call-with-temporary-directory
       (lambda (dir)
         (define cuda-dir (build-path dir "cuda"))
         (define way-around #rx"found but would not load.*XGBOOST_DEVICE=cpu loads it without")
         (check-false (regexp-match? way-around (load-with cuda-dir dir)))
         (compile-stub! (build-path cuda-dir library-path))
         (check-regexp-match way-around (load-with cuda-dir dir)))))))
