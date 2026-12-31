#lang racket/base

;; Calls in a parallel thread of Racket, which cannot enter atomic mode where it is
;; uninterruptible: the thread then never ends.  So each call is in a thread that has a time
;; limit, in another process.  Each OS thread has its own last error and log callback in XGBoost.

(module+ test
  (require (only-in compiler/find-exe find-exe)
           racket/runtime-path
           (only-in racket/string string-split)
           (only-in racket/system process*/ports)
           rackunit
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!))

  (define-runtime-path main "../main.rkt")
  (define-runtime-path foreign "../foreign.rkt")

  (define (in-file path)
    `(file ,(path->string path)))

  (define calls
    '((booster)
      (dmatrix X #:labels y)
      (quantile-dmatrix X #:labels y)
      (train data #:rounds 2 #:params quiet)
      (train data #:rounds 9 #:params quiet #:evals `(("train" . ,data)) #:verbose-eval #f
             #:early-stopping-rounds 2)
      (train data #:rounds 2 #:from model #:params quiet)
      (train data #:rounds 2 #:from model #:params refresh)
      (train data #:rounds 2 #:params quiet #:objective-fn gradients)
      (cv data #:rounds 2 #:folds 2 #:params quiet)
      (booster-set-param! model 'eta 0.1)
      (booster-set-param! model 'max_bin 64)
      (booster-set-config! model (booster-config model))
      (booster-update-one-iter! model 2 data)
      (booster-train-one-iter! model 3 data ones ones)
      (booster-eval-one-iter model 3 `(("train" . ,data)))
      (predict model data)
      (predict model X)
      (predict model data #:output 'contribs)
      (inplace-predict model X)
      (booster-dump model)
      (booster-feature-score model)
      (booster-slice model 0 1)
      (bytes->booster (booster->bytes model))
      (model-bytes->booster (booster->model-bytes model))
      (booster-reset! model)
      (xgb-regressor-fit X y #:n-estimators 2 #:params quiet)
      (xgb-classifier-fit X classes #:n-estimators 2 #:params quiet)
      (foreign:dmatrix-free! (dmatrix X))
      (foreign:booster-free! (booster))
      (for ([_ (in-range 3)])
        (booster-slice model 0 1)
        (collect-garbage))))

  (define body
    `((require ,(in-file main)
               (prefix-in foreign: (submod ,(in-file foreign) unsafe)))
      (define places (for/list ([i (in-range 40)]) i))
      (define X (for/list ([i (in-list places)]) (list i (modulo i 7))))
      (define y (for/list ([i (in-list places)]) (* 2.0 i)))
      (define classes (for/list ([i (in-list places)]) (modulo i 3))) ;; noqa
      (define ones (for/list ([_ (in-list places)]) 1.0)) ;; noqa
      (define quiet '((verbosity . 0)))
      (define refresh '((process_type . "update") (updater . "refresh") (verbosity . 0))) ;; noqa
      (define (gradients _predictions _data) ;; noqa
        (values ones ones))
      (define data (dmatrix X #:labels y))
      (define model (train data #:rounds 2 #:params quiet)) ;; noqa
      (define (done? call)
        (define result #f)
        (define (run)
          (set! result (with-handlers ([exn:fail? exn-message]) (call) 'done)))
        (sync/timeout 60 (thread run #:pool 'own))
        result)
      (define attempts (list ,@(for/list ([call (in-list calls)]) `(cons ',call (lambda () ,call)))))
      ;; The first that does not end may keep a lock.
      (for ([call (in-list attempts)])
        (define result (done? (cdr call)))
        (unless (eq? result 'done)
          (writeln (list (car call) result))
          (exit 1)))
      (exit 0)))

  (define (output-of program-body)
    (call-with-temporary-directory
     (lambda (dir)
       (define program (build-path dir "calls.rkt"))
       (apply write-program! program program-body)
       (define out (open-output-string))
       (define control
         (list-ref (process*/ports out (open-input-string "") 'stdout (find-exe) program) 4))
       (unless (sync/timeout 240 (thread (lambda () (control 'wait))))
         (control 'kill))
       (cons (control 'exit-code) (string-split (get-output-string out) "\n")))))

  (test-case "every call ends in a parallel thread"
    (check-equal? (output-of body) '(0)))

  ;; Each error has the name that the call gave, or that of the function in XGBoost.
  (define messages
    `((require ffi/vector
               (prefix-in foreign: ,(in-file foreign))
               (prefix-in foreign: (submod ,(in-file foreign) unsafe)))
      (define infinite (f32vector +inf.0))
      (define creators
        (list (lambda (name)
                (foreign:dmatrix-create-from-uri (string-append "/nonexistent/" name)))
              (lambda (name)
                (foreign:dmatrix-create-from-dense-array-interface (string-append "[" name)))
              (lambda (name)
                (foreign:dmatrix-create-from-columnar-array-interface (string-append "[" name)))
              (lambda (_name)
                (foreign:dmatrix-create-from-mat infinite 1 1))
              (lambda (_name)
                (foreign:dmatrix-create-from-columnar (list infinite)))))
      (define (work k)
        (for* ([i (in-range 20)]
               [(call j) (in-indexed creators)])
          (define name (format "file~a-~a-~a" k i j))
          (define message (with-handlers ([exn:fail? exn-message]) (call name)))
          (define pattern
            (case j
              [(3) "XGDMatrixCreateFromMat: .*`inf`"]
              [(4) "XGDMatrixCreateFromColumnar: .*`inf`"]
              [else (string-append name "[^0-9]")]))
          (unless (regexp-match? pattern message)
            (writeln (list pattern message)))))
      (define threads
        (for/list ([k (in-range 4)])
          (thread (lambda () (work k)) #:pool 'own)))
      (define ended? (andmap (lambda (t) (sync/timeout 60 t)) threads))
      (exit (if ended? 0 1))))

  (test-case "a call that fails in a parallel thread raises its own message"
    (check-equal? (output-of messages) '(0)))

  (define log-lines
    `((require racket/list
               ,(in-file main))
      (define rows '((1.0) (2.0) (3.0) (4.0)))
      (define lines (make-hasheq))
      (define lock (make-semaphore 1))
      (define (note! line)
        (when (regexp-match? "unused_by_a_thread" line)
          ;; Another thread runs meanwhile, which it does not in atomic mode.
          (sync (thread void))
          (void (predict quiet-model rows))
          (call-with-semaphore
           lock
           (lambda ()
             (hash-update! lines (current-thread) add1 0)))))
      (define (fit)
        (train rows #:labels '(1 2 3 4) #:rounds 1
               #:params '((verbosity . 1) (validate_parameters . #t) (unused_by_a_thread . 1))))
      (define quiet-model
        (train rows #:labels '(1 2 3 4) #:rounds 1 #:params '((verbosity . 0))))
      (define (run n)
        (hash-clear! lines)
        (define workers
          (for/list ([_ (in-range n)])
            (thread (lambda () (for ([_ (in-range 5)]) (fit))) #:pool 'own)))
        (unless (andmap (lambda (t) (sync/timeout 60 t)) workers)
          (exit 1))
        (for/list ([t (in-list workers)])
          (hash-ref lines t 0)))
      (xgboost-register-log-callback! note!)
      (void (fit))
      (define usual (hash-ref lines (current-thread) 0))
      (writeln (positive? usual))
      (writeln (remove-duplicates (cons (* 5 usual) (run 4))))
      (xgboost-register-log-callback! #f)
      (exit 0)))

  (test-case "the log callback gets the lines of each parallel thread, in that thread"
    (define result (output-of log-lines))
    (check-equal? (car result) 0)
    (check-match (cdr result) (list "#t" (pregexp "^[(][1-9][0-9]*[)]$")))))
