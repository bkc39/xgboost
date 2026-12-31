#lang racket/base

;; What a round is scored on, when XGBoost would read past the end of it.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in compiler/find-exe find-exe)
           (only-in racket/dict keyword-apply/dict)
           (only-in racket/list append* flatten)
           (only-in racket/math sqr)
           racket/runtime-path
           (only-in racket/string string-replace)
           (only-in racket/system system*)
           rackunit
           (only-in threading ~>)
           (prefix-in foreign: "../foreign.rkt")
           "../main.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!)
           "refusal.rkt"
           (only-in "used-matrices.rkt" native-calls))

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
    (for ([metric (in-list '("ams@0.5" "cox-nloglik" "mphe"))])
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

  (define (score b set)
    (booster-eval-one-iter b 1 (list (cons "valid" set))))

  (define (mixed-up-problem argument metric)
    (string-append argument
                   " has 1 label for each row, the model 2 outputs, and the metric "
                   metric
                   " mixes them up"))

  (test-case "a survival:cox model with a metric of its own scores two labels"
    (define b (fit #:eval-metric "rmse"))
    (booster-set-param! b "objective" "survival:cox")
    (define errors (map - (flatten (predict b two)) (append* (labels-of 2))))
    (define rmse (~> (map sqr errors) (apply + _) (/ (length errors)) sqrt))
    (define scores (~> (score b two) parse-eval-line))
    (check-equal? (hash-keys scores) '("valid-rmse"))
    (check-= (hash-ref scores "valid-rmse") rmse 1e-6))

  (test-case "a metric that would mix up the outputs of rows refuses one label for several"
    (define one (data 1))
    (define alphas '((objective . "reg:quantileerror") (quantile_alpha . "[0.2, 0.8]")))
    (for ([metric (in-list '("mphe" "ams@0.5" "cox-nloglik"))])
      (define (check-problem who argument set thunk)
        (check-refused 'read who
                       (list (mixed-up-problem argument metric) (format "evaluation set: ~s" set))
                       thunk))
      (for* ([rounds (in-list '(0 1))]
             [params (in-list '(() ((multi_strategy . "multi_output_tree"))))])
        (define b (train two #:rounds rounds #:params (append params quiet)))
        (booster-set-param! b "eval_metric" "rmse")
        (booster-set-param! b "eval_metric" metric)
        (check-problem 'booster-eval-one-iter "evals" "valid" (lambda () (score b one))))
      (check-problem 'train "#:evals" "same"
                     (lambda ()
                       (train one
                              #:rounds 1
                              #:params (append alphas quiet)
                              #:eval-metric metric
                              #:evals (list (cons "same" one))
                              #:verbose-eval #f)))
      (check-problem 'cv "X" "train"
                     (lambda ()
                       (cv one #:rounds 1 #:params (append alphas quiet) #:eval-metric metric)))))

  (test-case "the outputs of reg:normal and of expectiles are not mixed up either"
    (define one (data 1))
    (for ([own-params (in-list '(((objective . "reg:normal"))
                                 ((objective . "reg:expectileerror") (expectile_alpha 0.2 0.8))))]
          [metric (in-list '("normal-nloglik" "expectile"))])
      (define params (append own-params quiet))
      (define (fit-one #:eval-metric [eval-metric #f])
        (train one #:rounds 1 #:params params #:eval-metric eval-metric
               #:evals (list (cons "same" one)) #:verbose-eval #f))
      (define b (fit-one))
      (check-equal? (~> (score b one) parse-eval-line hash-keys) (list (string-append "valid-" metric)))
      (check-exn #rx"^booster-eval-one-iter: " (lambda () (score b two)))
      (for ([mixing (in-list '("mphe" "ams@0.5" "cox-nloglik"))])
        (define later (model-bytes->booster (booster->model-bytes b)))
        (check-pred string? (score later one))
        (booster-set-param! later "eval_metric" mixing)
        (refused read booster-eval-one-iter ((mixed-up-problem "evals" mixing)) (score later one))
        (refused read train ((mixed-up-problem "#:evals" mixing)) (fit-one #:eval-metric mixing))
        (refused read xgb-regressor-fit ((mixed-up-problem "#:eval-set" mixing))
                 (xgb-regressor-fit rows (flatten (labels-of 1))
                                    #:n-estimators 1
                                    #:params params
                                    #:eval-metric mixing
                                    #:eval-set (list (cons rows (flatten (labels-of 1)))))))))

  (test-case "the default metric of reg:pseudohubererror needs a label for each output"
    (define b (fit #:params '((objective . "reg:pseudohubererror"))))
    (for ([model (in-list (list b (model-bytes->booster (booster->model-bytes b))))])
      (refused read booster-eval-one-iter ((mixed-up-problem "evals" "mphe")) (score model (data 1)))
      (check-regexp-match #rx"valid-mphe" (score model two))))

  (test-case "other metrics take one label for several outputs, or XGBoost refuses them"
    (define (score-one metric)
      (score (with-metric metric) (data 1)))
    (check-regexp-match #rx"valid-merror" (score-one "merror"))
    (check-exn #rx"label and prediction size not match" (lambda () (score-one "rmse"))))

  (define (calls-to-score b sets)
    (native-calls (lambda () (booster-eval-one-iter b 1 sets))))

  ;; What is read is kept for a booster that has rounds.
  (define (calls-to-read b)
    (native-calls (lambda ()
                    (booster-boosted-rounds b)
                    (booster-config b))))

  (define (calls-to-count-labels-and-weights sets)
    (native-calls (lambda ()
                    (for* ([set (in-list sets)]
                           [field (in-list '("label" "weight"))])
                      (foreign:dmatrix-get-float-info (cdr set) field)))))

  (define (named-sets k n)
    (for/list ([i (in-range n)]) (cons (format "set ~a" i) (data k))))

  (test-case "the configuration is read once for all sets, until it changes"
    (for* ([k (in-list '(1 2))]
           [n (in-list '(1 3))])
      (define dtrain (data k))
      (define b (train dtrain #:rounds 2 #:params quiet))
      (define sets (named-sets k n))
      (define first-calls (calls-to-score b sets))
      (define later-calls (calls-to-score b sets))
      (define (calls-after change!)
        (change!)
        (calls-to-score b sets))
      (check-equal? first-calls
                    (+ later-calls (calls-to-read b) (calls-to-count-labels-and-weights sets)))
      (check-equal? (calls-after (lambda () (booster-update-one-iter! b 2 dtrain))) later-calls)
      (check-equal? (calls-after (lambda () (booster-set-param! b "eta" 0.1))) later-calls)
      (check-equal? (calls-after (lambda () (booster-set-param! b "lambda" 2)))
                    (+ later-calls (calls-to-read b)))))

  (test-case "a change that is refused on a copy leaves what was read, and one that is made does not"
    (for ([params (in-list '(() ((multi_strategy . "multi_output_tree"))))])
      (define b (train two #:rounds 2 #:params (append params quiet) #:eval-metric "rmse"))
      (score b two)
      (define later-calls (calls-to-score b two-again))
      (define config (booster-config b))
      (define changes
        (list (lambda (metric)
                (booster-set-param! b "eval_metric" metric))
              (lambda (metric)
                (booster-set-config!
                 b
                 (string-replace config "\"rmse\"" (format "\"~a\"" metric))))))
      (for ([change! (in-list changes)])
        (check-exn #rx"FFI call failed" (lambda () (change! "nothing")))
        (check-equal? (calls-to-score b two-again) later-calls)
        (change! "rmse")
        (check-equal? (calls-to-score b two-again) (+ later-calls (calls-to-read b))))
      (check-exn #rx"another number of outputs" (lambda () (booster-set-param! b "num_target" 3)))
      (check-equal? (calls-to-score b two-again) later-calls)
      (booster-set-param! b "eval_metric" "cox-nloglik")
      (refused read booster-eval-one-iter ((one-label-problem "evals" "cox-nloglik"))
               (score b two))))

  (test-case "before the first round, which may change the outputs, it is read every time"
    (define b (train two #:rounds 0 #:params quiet))
    (define (later-calls)
      (score b two)
      (calls-to-score b two-again))
    (define calls-without-rounds (later-calls))
    (booster-update-one-iter! b 0 two)
    (check < (later-calls) calls-without-rounds))

  (test-case "a round of training reads it once if a parameter changed, or else not at all"
    (define (calls k rounds parameter)
      (define dtrain (data k))
      (define sets (named-sets k 2))
      (define change
        (training-callback
         #:before-iteration (lambda (b round _scores)
                              (booster-set-param! b parameter (/ 1 (+ 2 round))))))
      (native-calls (lambda ()
                      (train dtrain #:rounds rounds #:params quiet #:evals sets #:verbose-eval #f
                             #:callbacks (list change)))))
    (define (calls-of-ten-rounds k parameter)
      (- (calls k 12 parameter) (calls k 2 parameter)))
    (for ([k (in-list '(1 2))])
      (check-equal? (- (calls-of-ten-rounds k "gamma") (calls-of-ten-rounds k "eta"))
                    (* 10 (calls-to-read (with-metric "rmse"))))))

  (test-case "a metric that a scored model gets later is refused, however it comes"
    (define cox (with-metric "cox-nloglik"))
    (define snapshot (foreign:booster-serialize-to-bytes cox))
    (define changes
      (list (lambda (b) (booster-set-param! b "eval_metric" "cox-nloglik"))
            (lambda (b) (foreign:booster-set-param! b "eval_metric" "cox-nloglik"))
            (lambda (b)
              (foreign:booster-set-params! b '(("eta" . "0.1") ("eval_metric" . "cox-nloglik"))))
            (lambda (b)
              (define config (booster-config b))
              (booster-set-config! b (string-replace config "\"rmse\"" "\"cox-nloglik\"")))
            (lambda (b) (foreign:booster-unserialize-from-bytes! b snapshot))))
    (define problem (one-label-problem "evals" "cox-nloglik"))
    (for ([change! (in-list changes)]
          [i (in-naturals)])
      (with-check-info (['change i])
        (define b (fit #:eval-metric "rmse"))
        (check-pred string? (score b two))
        (change! b)
        (refused read booster-eval-one-iter (problem) (score b two)))))

  (test-case "a metric that an objective or a metric gives the model after a round is refused"
    (define numbers (append* (labels-of 2)))
    (for ([keyword (in-list '(#:objective-fn #:metric-fn))]
          [result (in-list (list (lambda () (values numbers numbers)) (lambda () '("zero" . 0))))])
      (define model #f)
      (define calls 0)
      (define (change-later _predictions _dm)
        (set! calls (add1 calls))
        (when (= calls 2)
          (booster-set-param! model "eval_metric" "cox-nloglik"))
        (result))
      (check-refused 'read 'train (list (one-label-problem "#:evals" "cox-nloglik"))
                     (lambda ()
                       (keyword-apply/dict train (hash keyword change-later) (list two)
                                           #:callbacks (list (training-callback
                                                              #:before-training
                                                              (lambda (b) (set! model b))))
                                           #:rounds 3
                                           #:params quiet
                                           #:evals two-again
                                           #:verbose-eval #f)))
      (check-equal? calls 2)))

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
