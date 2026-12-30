#lang racket/base

;; What a round is scored on, when XGBoost would read past the end of it.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in compiler/find-exe find-exe)
           racket/runtime-path
           (only-in racket/system system*)
           rackunit
           "../main.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!)
           "refusal.rkt")

  (define-runtime-path main-file "../main.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))

  (define (labels-of k)
    (for/list ([i (in-range 24)])
      (for/list ([j (in-range k)]) (modulo (+ i j) 2))))

  (define (data k)
    (dmatrix rows #:labels (labels-of k)))

  (define two (data 2))
  (define two-again (list (cons "valid" (data 2))))
  (define quiet '((verbosity . 0)))

  (define (fit #:rounds [rounds 2]
               #:params [params '()]
               #:from [from #f]
               #:eval-metric [eval-metric #f]
               #:callbacks [callbacks '()])
    (train two
           #:rounds rounds
           #:params (append params quiet)
           #:from from
           #:eval-metric eval-metric
           #:callbacks callbacks
           #:evals two-again
           #:verbose-eval #f))

  (define (one-label-problem argument metric)
    (format "~a has 2 labels for each row, and the metric ~a takes one" argument metric))

  (define (with-metric metric)
    (define b (train two #:rounds 1 #:params quiet))
    (booster-set-param! b "eval_metric" metric)
    b)

  (test-case "a metric for one label refuses several, however it is given"
    (for ([metric (in-list '("ams@0.5" "ams@0" "cox-nloglik"))])
      (define in-evals (list (one-label-problem "#:evals" metric) "evaluation set: \"valid\""))
      (define (check-train thunk)
        (check-refused 'read 'train in-evals thunk))
      (define (check-score b)
        (check-refused 'read 'booster-eval-one-iter
                       (list (one-label-problem "evals" metric) "evaluation set: \"valid\"")
                       (lambda () (booster-eval-one-iter b 1 two-again))))
      (define b (with-metric metric))
      (check-train (lambda () (fit #:eval-metric metric)))
      (check-train (lambda () (fit #:eval-metric (list "rmse" metric))))
      (check-train (lambda () (fit #:params `((eval_metric . ,metric)))))
      (check-train (lambda () (fit #:from b)))
      (define give-metric!
        (training-callback
         #:after-iteration (lambda (model _round _scores)
                             (booster-set-param! model "eval_metric" metric))))
      (check-train (lambda () (fit #:callbacks (list give-metric!))))
      (check-score b)
      (check-score (bytes->booster (booster->bytes b)))
      (define loaded (model-bytes->booster (booster->model-bytes b)))
      (check-pred string? (booster-eval-one-iter loaded 1 two-again))
      (booster-set-param! loaded "eval_metric" metric)
      (check-score loaded)
      (refused read cv ((one-label-problem "X" metric) "evaluation set: \"train\"")
               (cv two #:rounds 1 #:params quiet #:eval-metric metric))))

  (test-case "a metric for one label scores one"
    (for ([metric (in-list '("ams@0.5" "cox-nloglik"))])
      (define one (dmatrix rows #:labels (map car (labels-of 1))))
      (define b
        (train one #:rounds 1 #:params quiet #:eval-metric metric #:evals (list (cons "same" one))
               #:verbose-eval #f))
      (check-equal? (map (lambda (scores) (map car scores)) (map cdr (booster-eval-history b)))
                    (list (list metric)))
      (check-pred string? (booster-eval-one-iter b 1 (list (cons "same" one))))))

  (test-case "the default metric of survival:cox takes one label"
    (define b (fit #:rounds 1 #:params '((disable_default_eval_metric . 1))))
    (define b-with-metric (train two #:rounds 1 #:params quiet))
    (for ([model (in-list (list b b-with-metric))])
      (booster-set-param! model "objective" "survival:cox"))
    (check-equal? (booster-eval-one-iter b 1 two-again) "[1]")
    (refused read booster-eval-one-iter ((one-label-problem "evals" "cox-nloglik"))
             (booster-eval-one-iter b-with-metric 1 two-again)))

  ;; With the metric "mphe", XGBoost would end the process.
  (define prelude
    `((require (only-in ffi/vector f32vector-length) (file ,(path->string main-file)))
      (define X ',rows)
      (define (with-labels k)
        (dmatrix X
                 #:labels (for/list ([i (in-range 24)])
                            (for/list ([j (in-range k)]) (modulo (+ i j) 2)))))
      (define (relabel! dm)
        (dmatrix-set-label! dm (for/list ([_ (in-range 24)]) '(1 0 1))))
      (define (ones margins _dm)
        (define numbers (for/list ([_ (in-range (f32vector-length margins))]) 1))
        (values numbers numbers))
      (define dtrain (with-labels 2))
      (define dvalid (with-labels 2))
      (define of-two (train dtrain #:rounds 1 #:params '((verbosity . 0))))
      (define (go-on given dtest
                     #:objective-fn [objective-fn #f]
                     #:metric-fn [metric-fn #f]
                     #:callbacks [callbacks '()])
        (train given
               #:from of-two
               #:rounds 3
               #:eval-metric "mphe"
               #:evals (list (cons "valid" dtest))
               #:objective-fn objective-fn
               #:metric-fn metric-fn
               #:callbacks callbacks
               #:verbose-eval #f))))

  ;; -> whether the program ended well, and what it printed
  (define (run form)
    (call-with-temporary-directory
     (lambda (dir)
       (define program (build-path dir "score.rkt"))
       (apply write-program! program
              `(,@prelude
                (with-handlers ([exn:fail? (lambda (e) (display (exn-message e)))])
                  ,form)))
       (define printed (open-output-string))
       (define ended?
         (parameterize ([current-output-port printed]
                        [current-error-port printed])
           (system* (find-exe) program)))
       (values ended? (get-output-string printed)))))

  (test-case "a set that is wider than the model is refused when it is scored"
    (for ([form (in-list
                 '((go-on X (with-labels 3) #:objective-fn ones)
                   (go-on dtrain dvalid
                          #:callbacks (list (training-callback
                                             #:after-iteration (lambda (_model _round _scores)
                                                                 (relabel! dvalid)))))
                   (go-on dtrain dvalid
                          #:metric-fn (lambda (_predictions _dm)
                                        (relabel! dvalid)
                                        '("zero" . 0)))))])
      (with-check-info (['form form])
        (define-values (ended? printed) (run form))
        (check-true ended?)
        (check-equal? printed
                      (string-append "train: #:evals has 3 labels for each row, the model 2 outputs"
                                     "\n  evaluation set: \"valid\""))))))
