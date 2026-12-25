#lang racket/base

;; The scores of each round, printing them, and early stopping.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in polars column-names ref series->list)
           (only-in racket/dict dict-keys dict-ref in-dict in-dict-values)
           (only-in racket/format ~s)
           (only-in racket/list append* first last make-list range)
           (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere with-output-to-string)
           (only-in racket/string string-split)
           rackunit
           syntax/parse/define
           (only-in threading ~>)
           (only-in "../core/callback.rkt"
                    built-in-callbacks
                    print-scores
                    training-callback-after-iteration
                    training-callback-after-training
                    training-callback-before-training)
           (only-in "../core/evaluation.rkt" parse-scores scores->string)
           (only-in "../core/train.rkt" boost!)
           (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
           "../main.rkt"
           "fixtures.rkt"
           "python-fixture.rkt")

  (define rows
    (for/list ([i (in-range 60)])
      (list (exact->inexact (modulo (* i 7) 60)) (exact->inexact (modulo (* i 11) 13)))))
  (define (labels noise)
    (for/list ([row (in-list rows)] [i (in-naturals)])
      (match-define (list x y) row)
      (+ (* x y) (* noise (modulo (* i 17) 5)))))
  (define dtrain (dmatrix rows #:labels (labels 20.0)))
  (define dvalid (dmatrix (reverse rows) #:labels (reverse (labels -20.0))))
  (define evals (list (cons "train" dtrain) (cons "valid" dvalid)))

  (define (fit #:rounds [rounds 12]
               #:evals [sets evals]
               #:patience [patience #f]
               #:maximize? [maximize? 'auto]
               #:verbose-eval [verbose-eval #f]
               #:eval-metric [eval-metric '("mae" "rmse")])
    (train dtrain
           #:rounds rounds
           #:evals sets
           #:early-stopping-rounds patience
           #:maximize? maximize?
           #:verbose-eval verbose-eval
           #:eval-metric eval-metric
           #:params '((max_depth . 2) (verbosity . 0))))

  (define (printed-lines thunk)
    (string-split (with-output-to-string thunk) "\n"))

  (define (printed-rounds thunk)
    (for/list ([line (in-list (printed-lines thunk))])
      (match-define (list _ round) (regexp-match #rx"^\\[([0-9]+)\\]\t" line))
      (string->number round)))

  (define (scores-of model set metric)
    (~> model booster-eval-history (dict-ref set) (dict-ref metric)))

  (define stopped (fit #:rounds 200 #:patience 2))

  (define (constant-scores _round)
    '(("valid" ("rmse" . 1.0))))

  (test-case "the history has a list per set and metric, in order, with a score per round"
    (define history (booster-eval-history (fit)))
    (check-equal? (dict-keys history) '("train" "valid"))
    (for ([metrics (in-dict-values history)])
      (check-equal? (dict-keys metrics) '("mae" "rmse"))
      (for ([scores (in-dict-values metrics)])
        (check-equal? (length scores) 12)
        (check-true (andmap flonum? scores))
        (check-true (> (first scores) (last scores))))))

  (test-case "without rounds or evaluation sets there is no history"
    (check-equal? (booster-eval-history (fit #:rounds 0)) '())
    (check-equal? (booster-eval-history (fit #:evals '())) '())
    (check-false (booster-best-iteration (fit)))
    (check-false (booster-best-score (fit))))

  (test-case "with no metric to compute, the history is empty and nothing is printed"
    (define (train-unscored)
      (train dtrain #:rounds 2 #:evals evals
             #:params '((disable_default_eval_metric . 1) (verbosity . 0))))
    (check-equal? (printed-lines train-unscored) '())
    (parameterize ([current-output-port (open-output-nowhere)])
      (check-equal? (booster-eval-history (train-unscored)) '())))

  (test-case "with an objective function the scores are the model's too"
    (define (squared-error margins dm)
      (values (map - (f32vector->list margins) (dmatrix-label dm))
              (make-list (dmatrix-rows dm) 1.0)))
    (define params '((max_depth . 2) (base_score . 0.5) (verbosity . 0)))
    (define (scores-with objective-fn)
      (~> (train dtrain #:rounds 5 #:evals evals #:objective-fn objective-fn #:verbose-eval #f
                 #:params params)
          (scores-of "valid" "rmse")))
    (for ([own (in-list (scores-with squared-error))]
          [built-in (in-list (scores-with #f))])
      (check-= own built-in 1e-5)))

  (test-case "#:eval-metric adds one or several metrics to those of #:params"
    (define (metrics-with eval-metric)
      (~> (train dtrain #:rounds 1 #:evals evals #:eval-metric eval-metric #:verbose-eval #f
                 #:params '((eval_metric . "mape") (verbosity . 0)))
          booster-eval-history
          (dict-ref "train")
          dict-keys))
    (check-equal? (metrics-with #f) '("mape"))
    (check-equal? (metrics-with 'mae) '("mape" "mae"))
    (check-equal? (metrics-with '("rmse" mae)) '("mape" "rmse" "mae")))

  (test-case "a metric that XGBoost names twice is recorded once"
    (define zeros-and-ones
      (dmatrix rows #:labels (for/list ([i (in-range 60)]) (if (< (modulo (* i 7) 60) 25) 1 0))))
    (define (fit-errors patience)
      (train zeros-and-ones
             #:rounds 6
             #:evals (list (cons "t" zeros-and-ones))
             #:objective "binary:logistic"
             #:eval-metric '("error" "logloss" "error@0.5")
             #:early-stopping-rounds patience
             #:verbose-eval #f
             #:verbosity 0))
    (define history (booster-eval-history (fit-errors #f)))
    (check-equal? (dict-keys (dict-ref history "t")) '("error" "logloss"))
    (check-equal? (column-names (eval-history->dataframe history)) '("t-error" "t-logloss"))
    (define decided (fit-errors 1))
    (check-equal? (booster-best-score decided) (last (scores-of decided "t" "logloss"))))

  (test-case "a long line of scores does not have each round evaluated twice"
    (define (native-calls name rounds)
      (define calls 0)
      (define sets (list (cons name dtrain) (cons (string-append name "2") dvalid)))
      (parameterize ([current-pointer-window-hook (lambda () (set! calls (add1 calls)))])
        (fit #:rounds rounds #:evals sets #:eval-metric '("mae" "rmse" "mape")))
      calls)
    (define long (make-string 300 #\x))
    (check-equal? (- (native-calls long 30) (native-calls long 10))
                  (- (native-calls "x" 30) (native-calls "x" 10))))

  (test-case "early stopping keeps every tree, and 'best predicts with the best rounds"
    (define best (booster-best-iteration stopped))
    (define rounds (booster-boosted-rounds stopped))
    (check-true (< 0 best))
    (check-equal? rounds (+ best 3))
    (check-equal? (length (scores-of stopped "valid" "rmse")) rounds)
    (define columns (list (list->f32vector (map car rows)) (list->f32vector (map cadr rows))))
    (define expected (predict (booster-slice stopped 0 (add1 best)) dvalid))
    (check-not-equal? (predict stopped dvalid) expected)
    (check-equal? (predict stopped dvalid #:iteration-range 'best) expected)
    (define in-order (reverse expected))
    (check-equal? (inplace-predict stopped rows #:iteration-range 'best) in-order)
    (check-equal? (inplace-predict-columns stopped columns #:iteration-range 'best) in-order)
    (check-equal? (inplace-predict-csr stopped
                                       (list->u64vector (range 0 122 2))
                                       (list->u32vector (append* (make-list 60 '(0 1))))
                                       (list->f32vector (append* rows))
                                       2
                                       #:iteration-range 'best)
                  in-order))

  (test-case "the best score is its entry in the history"
    (check-eqv? (booster-best-score stopped)
                (list-ref (scores-of stopped "valid" "rmse") (booster-best-iteration stopped)))
    (check-eqv? (booster-best-score stopped) (apply min (scores-of stopped "valid" "rmse"))))

  (test-case "#:maximize? overrides the metric's name"
    (define worsening
      (fit #:rounds 50 #:evals (list (cons "train" dtrain)) #:patience 4 #:maximize? #t))
    (check-equal? (booster-best-iteration worsening) 0)
    (check-equal? (booster-boosted-rounds worsening) 5))

  (test-case "a scripted sequence stops where Python's does"
    (define fixture (read-fixture "other/stopping"))
    (check-equal? (fixture-value fixture 'xgboost) (xgboost-version))
    (for ([sequence (in-list (fixture-ref fixture 'sequences))])
      (match-define (list metric maximize? patience min-delta scores rounds best-round best-score)
        sequence)
      (define model (train dtrain #:rounds 0))
      (define stopping
        (early-stopping #:rounds patience #:maximize? maximize? #:min-delta min-delta))
      ;; Twice: a callback begins anew with each training.
      (for ([_ (in-range 2)])
        ((training-callback-before-training stopping) model)
        (define stop
          (for/first ([score (in-list scores)]
                      [round (in-naturals)]
                      #:when (let ([scores `(("valid" (,metric . ,score)))])
                               (eq? ((training-callback-after-iteration stopping) model round scores)
                                    #t)))
            (add1 round)))
        (with-check-info (['sequence sequence])
          (check-equal? (or stop (length scores)) rounds)
          (check-equal? (booster-best-iteration model) best-round)
          (check-equal? (booster-best-score model) best-score)))))

  (test-case "a hook that stops the training does not keep the others from running"
    (define (events-when-stopping-in stopping-hook)
      (define events '())
      (define (note! . event)
        (set! events (cons event events)))
      (define (recorder name stops-in)
        (define ((hook kind) _model round _scores)
          (note! name kind round)
          (eq? kind stops-in))
        (training-callback #:before-training (lambda (_model) (note! name 'before-training))
                           #:before-iteration (hook 'before)
                           #:after-iteration (hook 'after)
                           #:after-training (lambda (_model) (note! name 'after-training))))
      (boost! (booster)
              3
              (list (recorder 'first stopping-hook) (recorder 'second #f))
              #:update! (lambda (round) (note! 'update round))
              #:scores constant-scores)
      (reverse events))
    (check-equal? (events-when-stopping-in 'before)
                  '((first before-training) (second before-training)
                    (first before 0) (second before 0)
                    (first after-training) (second after-training)))
    (check-equal? (events-when-stopping-in 'after)
                  '((first before-training) (second before-training)
                    (first before 0) (second before 0)
                    (update 0)
                    (first after 0) (second after 0)
                    (first after-training) (second after-training))))

  (test-case "scores are printed before early stopping sees them"
    (define model (train dtrain #:rounds 0))
    (define best-when-printed 'nothing-printed)
    (define port
      (make-output-port 'scores
                        always-evt
                        (lambda (_bytes start end _buffer? _breakable?)
                          (set! best-when-printed (booster-best-iteration model))
                          (- end start))
                        void))
    (parameterize ([current-output-port port])
      (boost! model
              1
              (built-in-callbacks #:verbose-eval #t #:early-stopping-rounds 1 #:maximize? 'auto)
              #:update! void
              #:scores constant-scores))
    (check-false best-when-printed)
    (check-equal? (booster-best-iteration model) 0))

  (test-case "the best round survives saving, but not slicing"
    (define (check-best model)
      (check-equal? (booster-best-iteration model) (booster-best-iteration stopped))
      (check-equal? (booster-best-score model) (booster-best-score stopped))
      (check-equal? (booster-eval-history model) '()))
    (call-with-temporary-directory
     (lambda (dir)
       (for ([name (in-list '("model.json" "model.ubj"))])
         (define file (build-path dir name))
         (save-model stopped file)
         (check-best (load-model file)))))
    (for ([format (in-list '("json" "ubj"))])
      (~> stopped (booster->model-bytes #:format format) model-bytes->booster check-best))
    (~> stopped booster->bytes bytes->booster check-best)
    (define slice (booster-slice stopped 0 2))
    (check-false (booster-best-iteration slice))
    (check-false (booster-best-score slice))
    (check-equal? (booster-eval-history slice) '()))

  (test-case "an attribute that is not a number is an error that names it"
    (define model (booster))
    (for ([iteration (in-list '("soon" "-1" "1.5" "" "#x10" "6/2" "1e2" "3.0" "+3" " 3"))])
      (booster-set-attr! model "best_iteration" iteration)
      (check-exn #rx"^booster-best-iteration: .*best_iteration"
                 (lambda () (booster-best-iteration model))))
    (for ([score (in-list '("good" "" "1#" "1/2" "#x10" "1e" "1+2i" "+inf.0" "+nan.0" "1 2"))])
      (booster-set-attr! model "best_score" score)
      (check-exn (regexp (string-append "^booster-best-score: .*best_score.*"
                                        (regexp-quote (~s score))))
                 (lambda () (booster-best-score model)))))

  (test-case "a score is read as Python writes it"
    (define model (booster))
    (for ([(text score) (in-dict '(("0.5" . 0.5) ("-2" . -2.0) ("1e-05" . 1e-05) ("1.5e+16" . 1.5e16)
                                   ("inf" . +inf.0) ("-inf" . -inf.0) ("nan" . +nan.0)))])
      (booster-set-attr! model "best_score" text)
      (check-equal? (booster-best-score model) score)))

  (test-case "every period-th round is printed, and the last"
    (define (rounds-with verbose-eval rounds)
      (printed-rounds (lambda () (fit #:rounds rounds #:verbose-eval verbose-eval))))
    (check-equal? (rounds-with #t 7) (range 7))
    (check-equal? (rounds-with 1 7) (range 7))
    (check-equal? (rounds-with 5 12) '(0 5 10 11))
    (check-equal? (rounds-with 5 11) '(0 5 10))
    (check-equal? (rounds-with 5 1) '(0))
    (check-equal? (printed-rounds (lambda () (fit #:rounds 200 #:patience 2 #:verbose-eval 1000)))
                  (list 0 (sub1 (booster-boosted-rounds stopped)))))

  (test-case "a round left unprinted by one training is not printed by the next"
    (define printing (print-scores 5))
    (define model (booster))
    (define (print-with hook . arguments)
      (with-output-to-string (lambda () (apply (hook printing) model arguments))))
    (define (print-round round)
      (print-with training-callback-after-iteration round (constant-scores round)))
    (print-with training-callback-before-training)
    (check-equal? (print-round 1) "")
    (print-with training-callback-before-training)
    (check-equal? (print-with training-callback-after-training) "")
    (check-equal? (print-round 1) "")
    (check-equal? (print-with training-callback-after-training) "[1]\tvalid-rmse:1.00000\n"))

  (test-case "a printed line has every score, with five decimals"
    (define line (last (printed-lines (lambda () (fit #:verbose-eval #t)))))
    (define model (fit))
    (define (rounded set metric)
      (~> model (scores-of set metric) last (real->decimal-string 5)))
    (check-equal? line
                  (format "[11]\ttrain-mae:~a\ttrain-rmse:~a\tvalid-mae:~a\tvalid-rmse:~a"
                          (rounded "train" "mae") (rounded "train" "rmse")
                          (rounded "valid" "mae") (rounded "valid" "rmse")))
    (define odd '(("a" ("x" . +nan.0) ("y" . +inf.0)) ("b" ("x" . -inf.0) ("y" . -2e-6))))
    (check-equal? (scores->string 3 odd)
                  "[3]\ta-x:nan\ta-y:inf\tb-x:-inf\tb-y:-0.00000"))

  (test-case "scores are printed by default, but only if there are any"
    (define-syntax-parse-rule (lines argument ...)
      (length (printed-lines (lambda () (train dtrain #:verbosity 0 argument ...)))))
    (check-equal? (lines #:evals evals #:rounds 3) 3)
    (check-equal? (lines #:evals evals #:rounds 3 #:verbose-eval #f) 0)
    (check-equal? (lines #:evals evals #:rounds 0) 0)
    (check-equal? (lines #:rounds 3) 0)
    (check-equal? (lines #:rounds 3 #:verbose-eval 1) 0))

  (test-case "printing changes neither scores nor predictions"
    (define silent (fit))
    (for ([verbose-eval (in-list '(#t 1 5))])
      (define model
        (parameterize ([current-output-port (open-output-nowhere)])
          (fit #:verbose-eval verbose-eval)))
      (check-equal? (booster-eval-history model) (booster-eval-history silent))
      (check-equal? (predict model dvalid) (predict silent dvalid))))

  (test-case "a metric is computed only with evaluation sets"
    (define (train-with sets)
      (fit #:rounds 2 #:evals sets #:eval-metric "map"))
    (check-equal? (booster-boosted-rounds (train-with '())) 2)
    (check-exn exn:fail? (lambda () (train-with evals))))

  (test-case "scores that are not finite, and names with punctuation, are read"
    (check-equal? (parse-scores "[2]\ta-b-mae:inf\ta-b-auc:-inf\tc:d e-mae:nan\tc:d e-auc:-nan"
                                '("a-b" "c:d e"))
                  '(("a-b" ("mae" . +inf.0) ("auc" . -inf.0))
                    ("c:d e" ("mae" . +nan.0) ("auc" . +nan.0))))
    (check-equal? (parse-eval-line
                   "[2]\ta-b-mae:inf\tc:d e-mae:-inf\tx-auc:nan\ty-auc:1\tz-auc:1e-05")
                  (hash "a-b-mae" +inf.0 "c:d e-mae" -inf.0 "x-auc" +nan.0 "y-auc" 1.0
                        "z-auc" 1e-05))
    (define names '("a-b" "c:d" "e f" "-" ":" "" "a" "mae:1" "Prüfung"))
    (define model (fit #:rounds 2 #:evals (for/list ([name (in-list names)]) (cons name dvalid))))
    (define history (booster-eval-history model))
    (check-equal? (dict-keys history) names)
    (for ([metrics (in-dict-values history)])
      (check-equal? metrics (dict-ref history "a"))))

  (test-case "a DataFrame of the history has a column per set and metric"
    (define history (booster-eval-history (fit)))
    (define frame (eval-history->dataframe history))
    (check-equal? (column-names frame) '("train-mae" "train-rmse" "valid-mae" "valid-rmse"))
    (check-equal? (~> frame (ref "valid-rmse") series->list)
                  (~> history (dict-ref "valid") (dict-ref "rmse")))
    (define odd '(1.0 +inf.0 -inf.0 +nan.0))
    (check-equal? (~> `(("a-b" ("c" . ,odd))) eval-history->dataframe (ref "a-b-c") series->list)
                  odd))

  (test-case "the examples of the reference"
    (check-true (eval-history/c (booster-eval-history stopped)))
    (check-false (eval-history/c '(("valid" ("rmse" 1)))))
    (define model
      (train dtrain
             #:rounds 1000
             #:evals `(("train" . ,dtrain) ("valid" . ,dvalid))
             #:eval-metric '("mae" "rmse")
             #:early-stopping-rounds 20
             #:verbose-eval #f))
    (check-equal? (~> model booster-eval-history (dict-ref "valid") (dict-ref "rmse") length)
                  (booster-boosted-rounds model))
    (check-equal? (length (predict model dvalid #:iteration-range 'best)) (length rows))
    (check-equal? (~> model booster-eval-history eval-history->dataframe (ref "valid-rmse")
                      series->list)
                  (scores-of model "valid" "rmse"))))
