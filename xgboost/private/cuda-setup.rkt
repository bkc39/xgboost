#lang racket/base

(require (only-in compiler/find-exe find-exe)
         (only-in ffi/unsafe _fun _string -> get-ffi-obj)
         (only-in racket/match == match)
         (only-in racket/path file-name-from-path)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in "cuda-choice.rkt"
                  first-gpu-problem
                  fits?
                  fitting-wheel
                  gpus-too-old?
                  machine
                  machine-problem
                  machine?)
         (only-in "cuda-fetch.rkt" fetch-cuda-library intact-cuda-copy)
         (only-in "cuda-library.rkt"
                  bad-device-message
                  cuda-copies
                  cuda-copy-dir
                  cuda-copy-wheel
                  cuda-dir
                  cuda-directory
                  cuda-platform?
                  cuda-root
                  current-cuda-roots
                  current-driver-version
                  device-setting
                  fetch-command
                  locate-cuda-library
                  one-line
                  runnable-copy
                  unused-cuda-message
                  warn-of-bad-device)
         (only-in "cuda-wheel.rkt"
                  cuda-wheel-name
                  cuda-wheel?
                  current-cuda-wheels
                  most-compatible-wheel)
         (only-in "custodian.rkt" call-with-custodian)
         (only-in "native-location.rkt" cuda-mismatch current-native-platform package-location))

(provide current-glibc
         current-gpu-control
         current-probe
         fetch-cuda!
         no-driver
         probe-driver
         probe-timeout
         setup-cuda!)

(define-runtime-path driver-program "cuda-driver.rkt")

(define probe-timeout (make-parameter 20))

(define (read-state out)
  (with-handlers ([exn:fail:read? (lambda (_) 'crashed)])
    (match (read out)
      [(? eof-object?) 'crashed]
      [state state])))

;; In a process of its own, since a broken driver can hang or crash.
(define (probe-driver #:program [program driver-program])
  (call-with-custodian
   (lambda ()
     (define discard (open-output-file "/dev/null" #:exists 'append))
     (define-values (process out in _err)
       (parameterize ([current-subprocess-custodian-mode 'kill])
         (subprocess #f #f discard (find-exe) program)))
     (close-output-port in)
     (define answer (make-channel))
     (thread (lambda ()
               (sync process)
               (channel-put answer (read-state out))))
     (or (sync/timeout (probe-timeout) answer) 'timeout))))

(define current-probe (make-parameter probe-driver))

(define no-device 100)
(define stub-library 34)
(define driver-mismatch 803)

(define current-gpu-control (make-parameter "/dev/nvidiactl"))

(define (closed-gpu)
  (define control (current-gpu-control))
  (and (not (equal? (getenv "CUDA_VISIBLE_DEVICES") ""))
       (file-exists? control)
       (with-handlers ([exn:fail:filesystem?
                        (lambda (_) (format "this user cannot open the NVIDIA GPU (~a): get access to it" control))])
         (define-values (in out) (open-input-output-file control #:exists 'update))
         (close-input-port in)
         (close-output-port out)
         #f)))

(define (probed-version state)
  (match state
    [(or (list 'driver version _) (list 'error _ version)) version]
    [_ #f]))

;; -> a machine, why there is none, or #f where there is no GPU
(define (find-machine state)
  (match state
    [(or 'none
         (list 'driver _ '())
         (list 'error (== no-device) _)
         (list 'error (== stub-library) _))
     (closed-gpu)]
    [(list 'driver (? number? version) (list (? number? gpus) ...)) ;; noqa
     (machine version gpus)]
    [(list 'error (== driver-mismatch) _)
     "the NVIDIA driver was updated, and the old one still runs (error 803): reboot"]
    [(list 'error code _)
     (format "the NVIDIA driver answered with error ~a: see that `nvidia-smi` works" code)]
    ['timeout
     (format "the NVIDIA driver did not answer within ~a s: see that `nvidia-smi` works" (probe-timeout))]
    [_ "asking the NVIDIA driver for its GPUs failed: see that `nvidia-smi` works"]))

(define (glibc-version)
  (define query (get-ffi-obj "gnu_get_libc_version" #f (_fun -> _string) (lambda () #f)))
  (and query (query)))

(define current-glibc (make-parameter glibc-version))

(define (glibc-problem)
  (match ((current-glibc))
    [(regexp #px"^2[.](\\d+)" (list _ (app string->number minor)))
     #:when (>= minor 28)
     #f]
    [found
     (format (string-append "it needs glibc 2.28 or later, but this system has ~a; "
                            "XGBOOST_DEVICE=cpu keeps the install from trying")
             (or found "another libc"))]))

(define (report! reason)
  (eprintf "xgboost: installed no CUDA library: ~a\n" (one-line reason))
  #f)

(define (report-failure! e)
  (report! (format "~a; to try again, run `~a`" (exn-message e) fetch-command)))

(define (tell! note)
  (when note
    (eprintf "xgboost: ~a\n" note)))

(define (fetch-now! wheel root note)
  (cond
    [(or (glibc-problem) (cuda-mismatch (package-location))) => report!]
    [else
     (define dir (fetch-cuda-library root wheel))
     (tell! note)
     dir]))

;; note: what to say after a download, or #f
;; -> the directory of an intact copy, downloaded if there is none in the roots
(define (obtain! wheel root roots [note #f])
  (define copy (intact-cuda-copy roots (list wheel)))
  (if copy
      (cuda-copy-dir copy)
      (fetch-now! wheel root note)))

;; found: a machine, or something else if there is none; copy: the one that a program
;; loads, or #f
;; -> the wheel to have, why there is none, or found. The copy is kept if it works,
;; though another wheel may fit too.
(define (choose-wheel found copy)
  (define wheel (and copy (cuda-copy-wheel copy)))
  (cond
    [(not (machine? found)) (or wheel found)]
    [(and wheel (fits? wheel found)) wheel]
    [(fitting-wheel found)]
    [else (machine-problem found)]))

(define (unused-copy-message copy problem)
  (format (string-append "the CUDA library in ~a is of no use here: ~a; programs still load it, "
                         "until you delete it or set XGBOOST_DEVICE=cpu")
          (cuda-copy-dir copy)
          problem))

;; anyway?: also where the machine cannot use one, or does not answer. It is then
;; the wheel that runs on the most machines.
;; driver-version: asked where the probe did not learn it
(define (obtain-fitting! root roots #:anyway? anyway? #:driver-version driver-version)
  (define state ((current-probe)))
  (define found (find-machine state))
  (define copy
    (match (cuda-copies roots (current-cuda-wheels))
      ['() #f]
      [copies (runnable-copy copies (or (probed-version state) (driver-version)))]))
  (match (choose-wheel found copy)
    [(? cuda-wheel? wheel)
     (tell! (and (eq? state 'timeout) found))
     (obtain! wheel root roots (and (machine? found) (first-gpu-problem found)))]
    [problem
     #:when anyway?
     (obtain! (most-compatible-wheel)
              root
              roots
              (and problem (format "this machine cannot use the CUDA library yet: ~a" problem)))]
    [#f #f]
    [problem
     #:when copy
     (tell! (unused-copy-message copy problem))]
    [problem
     #:when (and (machine? found) (gpus-too-old? found))
     (report! (format "~a; XGBOOST_DEVICE=cpu ends this message" problem))]
    [problem (report! (format "~a, then run `~a`" problem fetch-command))]))

(define (tell-of-use wheel dir)
  (define reason (unused-cuda-message))
  (cond
    [reason (eprintf "xgboost: programs use the CPU library: ~a\n" reason)]
    [(equal? (locate-cuda-library (current-cuda-wheels)) dir) (void)]
    [else (printf "xgboost: it is used only where XGBOOST_DEVICE is ~s\n" (cuda-wheel-name wheel))]))

(define (report-platform!)
  (report! (format "there is none for ~a, only for x86_64-linux" (current-native-platform))))

(define (fetch-cuda! #:root [root (cuda-root #t)])
  (define roots (current-cuda-roots))
  (define (obtain-any!)
    (define setting (device-setting))
    (cond
      [(not (cuda-platform?)) (report-platform!)]
      [(cuda-wheel? setting) (obtain! setting root roots)]
      [else (obtain-fitting! root roots #:anyway? #t #:driver-version (current-driver-version))]))
  (warn-of-bad-device)
  (define dir (with-handlers ([exn:fail? report-failure!]) (obtain-any!)))
  (when dir
    (printf "xgboost: the CUDA library is in ~a\n" dir)
    (match (device-setting)
      ['cpu (displayln "xgboost: it is not used while XGBOOST_DEVICE is \"cpu\"")]
      [(? cuda-wheel? wheel) (tell-of-use wheel dir)]
      [_ (void)]))
  dir)

(define (hermetic-build?)
  (or (getenv "PLT_PKG_BUILD_SERVICE")
      (and (getenv "NIX_BUILD_TOP") (not (getenv "IN_NIX_SHELL")))))

;; For setup, where only the probe, in a process of its own, may load the driver.
(define (no-driver)
  #f)

(define (install-if-wanted! root roots)
  (match (device-setting)
    ['cpu (void)]
    [(or 'auto 'invalid)
     #:when (not (cuda-platform?))
     (void)]
    [_
     #:when (not (cuda-platform?))
     (report-platform!)]
    ['invalid
     #:when (intact-cuda-copy roots (current-cuda-wheels))
     (void)]
    ['invalid (report! (format "~a; to get it, run `~a`" (bad-device-message) fetch-command))]
    [(? cuda-wheel? wheel) (obtain! wheel root roots)]
    [setting
     (obtain-fitting! root roots #:anyway? (eq? setting 'cuda) #:driver-version no-driver)]))

;; Directories of other versions, and of a download of theirs that was cut off.
(define (leftovers root)
  (define directory (cuda-directory root))
  (define used
    (for*/list ([wheel (in-list (current-cuda-wheels))]
                [suffix (in-list '("" ".part"))])
      (format "~a~a" (file-name-from-path (cuda-dir root wheel)) suffix)))
  (for/list ([name (in-list (if (directory-exists? directory)
                                (directory-list directory)
                                '()))]
             #:unless (member (path->string name) used)
             #:when (directory-exists? (build-path directory name)))
    (build-path directory name)))

(define (tell-of-leftovers root)
  (for ([dir (in-list (leftovers root))])
    (define told (path-add-extension dir #".told" #"."))
    (unless (file-exists? told)
      (printf (string-append "xgboost: ~a holds the CUDA library of another version of xgboost: "
                             "you can delete it, unless another Racket uses that version\n")
              dir)
      (with-handlers ([exn:fail:filesystem? void])
        (call-with-output-file* told void)))))

(define (setup-cuda! user-specific? #:root [root (cuda-root user-specific?)])
  (unless (hermetic-build?)
    (with-handlers ([exn:fail? report-failure!])
      (install-if-wanted! root
                          (if user-specific?
                              (current-cuda-roots)
                              (list root))))
    (with-handlers ([exn:fail:filesystem? void])
      (when root
        (tell-of-leftovers root)))
    (void)))
