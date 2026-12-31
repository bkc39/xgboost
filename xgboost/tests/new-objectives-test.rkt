#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list first flatten second)
           (only-in racket/match match-define)
           rackunit
           syntax/parse/define
           (only-in threading ~>)
           "../main.rkt"
           (only-in "estimator-data.rkt" X numbers)
           "refusal.rkt")

  (define dm (dmatrix X #:labels numbers))

  (define (fit objective #:rounds [rounds 20] #:data [data dm] . params)
    (train data
           #:objective objective
           #:rounds rounds
           #:max-depth 2
           #:params (cons '(verbosity . 0) params)))

  (define expectiles (fit "reg:expectileerror" '(expectile_alpha . (0.1 0.5 0.9))))
  (define normal (fit "reg:normal"))
  (define squared-log (fit "reg:squaredlog1perror"))
  (define models (hash 'expectiles expectiles 'normal normal 'squared-log squared-log))

  (define (check-near actual expected tolerance)
    (check-equal? (length actual) (length expected))
    (for ([a (in-list actual)] [e (in-list expected)])
      (check-= a e (* tolerance (max 1 (abs e))))))

  (define (shape-of model [data dm])
    (predictions-shape (predict model data #:as 'predictions)))

  (test-case "expectiles have an output for each alpha, reg:normal two, the squared log error one"
    (define n (dmatrix-rows dm))
    (check-equal? (shape-of expectiles) (list n 3))
    (check-equal? (shape-of (fit "reg:expectileerror" '(expectile_alpha . 0.5))) (list n))
    (check-equal? (shape-of (fit "reg:expectileerror" '(expectile_alpha . "0.1,0.5"))) (list n))
    (check-equal? (shape-of normal) (list n 2))
    (check-equal? (shape-of squared-log) (list n))
    (check-equal? (~> (xgb-regressor-fit X numbers
                                         #:objective "reg:expectileerror"
                                         #:params '((expectile_alpha . (0.2 0.8))))
                      (xgb-regressor-predict '((0 0 0) (1 1 1)))
                      (map length _))
                  '(2 2)))

  (define two-targets
    (dmatrix X #:labels (for/list ([y (in-list numbers)]) (list y (* 2 y)))))

  (test-case "the squared log error takes several labels for each row, the others one"
    (define both (fit "reg:squaredlog1perror" #:data two-targets))
    (check-equal? (shape-of both two-targets) (list (dmatrix-rows two-targets) 2))
    (check-equal? (map first (predict both two-targets)) (predict squared-log dm))
    (check-exn #rx"^train: .*requires a single response column"
               (lambda () (fit "reg:normal" #:data two-targets)))
    (check-exn #rx"^train: .*not yet supported by the expectile loss"
               (lambda ()
                 (fit "reg:expectileerror" '(expectile_alpha . (0.1 0.9)) #:data two-targets))))

  (test-case "the values of reg:normal are its margins"
    (check-equal? (predict normal dm) (predict normal dm #:output 'margin)))

  (test-case "expectiles never decrease along a row: a margin is the step before softplus"
    (for ([row (in-list (predict expectiles dm))]
          [margins (in-list (predict expectiles dm #:output 'margin))])
      (check-true (apply < row))
      (define expected
        (for/fold ([sums '()] [sum #f] #:result (reverse sums))
                  ([margin (in-list margins)])
          (define next (if sum (+ sum 1e-6 (log (+ 1 (exp margin)))) margin))
          (values (cons next sums) next)))
      (check-near row expected 1e-5)))

  (test-case "a value of reg:squaredlog1perror is exp(margin) - 1"
    (check-near (predict squared-log dm)
                (for/list ([margin (in-list (predict squared-log dm #:output 'margin))])
                  (- (exp margin) 1))
                1e-6))

  (test-case "the contributions add up to the margin of each output"
    (for ([(name model) (in-hash models)])
      (define contributions (predict model dm #:output 'contribs))
      (define by-output
        (if (list? (first (first contributions))) (apply append contributions) contributions))
      (with-check-info (['model name])
        (check-near (for/list ([shares (in-list by-output)]) (apply + shares))
                    (flatten (predict model dm #:output 'margin))
                    1e-5))))

  (test-case "a list of numbers is XGBoost's list"
    (define (bytes-with alpha [objective "reg:expectileerror"] [name 'expectile_alpha])
      (booster->model-bytes (fit objective (cons name alpha) #:rounds 3)))
    (define expected (bytes-with "[0.1,0.9]"))
    (for ([alpha (in-list '((0.1 0.9) (1/10 9/10)))])
      (check-equal? (bytes-with alpha) expected))
    (check-not-equal? (bytes-with '(0.2 0.9)) expected)
    (check-equal? (bytes-with '(0 1e-7 1)) (bytes-with "[0, 0.0000001, 1]"))
    (check-equal? (bytes-with '(0.1 0.9) "reg:quantileerror" 'quantile_alpha)
                  (bytes-with "[0.1,0.9]" "reg:quantileerror" 'quantile_alpha))
    (check-equal? (booster->model-bytes
                   (train dm
                          #:rounds 3
                          #:max-depth 2
                          #:params (hash 'expectile-alpha '(0.1 0.9)
                                         'objective "reg:expectileerror"
                                         'verbosity 0)))
                  expected)
    (define (bytes-after-setting alpha)
      (define b (fit "reg:expectileerror" '(expectile_alpha . (0.4 0.6)) #:rounds 0))
      (booster-set-param! b 'expectile_alpha alpha)
      (booster-update-one-iter! b 0 dm)
      (booster->model-bytes b))
    (check-equal? (bytes-after-setting '(0.1 0.9)) (bytes-after-setting "[0.1,0.9]"))
    (check-not-equal? (bytes-after-setting '(0.1 0.9)) (bytes-after-setting '(0.4 0.6)))
    (define (bytes-from score)
      (booster->model-bytes (fit "reg:normal" (cons 'base_score score) #:rounds 3)))
    (check-equal? (bytes-from '(1 0.5)) (bytes-from "[1,0.5]"))
    (define (bytes-constrained . params)
      (booster->model-bytes (apply fit "reg:squarederror" params)))
    (define constrained (bytes-constrained '(monotone_constraints 1 0 0)))
    (check-equal? constrained (bytes-constrained '(monotone_constraints . "(1,0,0)")))
    (check-not-equal? constrained (bytes-constrained)))

  (test-case "a first score for each output"
    (check-equal? (predict (fit "reg:normal" '(base_score . (1 0.5)) #:rounds 0) '((0 0 0)))
                  '((1.0 0.5)))
    (for ([score (in-list '((1 +nan.0) (1 +inf.0) (1 -inf.0) (1 0.5 3)))])
      (check-exn #rx"^train: .*base_score"
                 (lambda () (fit "reg:normal" (cons 'base_score score) #:rounds 1))))
    (define (first-scores base-score)
      (predict (fit "reg:expectileerror"
                    '(expectile_alpha 0.1 0.5 0.9)
                    (cons 'base_score base-score)
                    #:rounds 0)
               '((0 0 0))))
    (check-equal? (first-scores '(1 2 3)) '((1.0 2.0 3.0)))
    (check-near (flatten (first-scores '(3 2 1))) '(3 3 3) 1e-5))

  (define-syntax-parse-rule (refused-value name value problem)
    (let* ([key name] [v value] [params (list (cons key v))])
      (refused contract train ("the #:params argument of" problem) (train dm #:params params))
      (refused contract cv ("the #:params argument of" problem) (cv dm #:params params))
      (refused contract xgb-regressor-fit ("the #:params argument of" problem)
               (xgb-regressor-fit X numbers #:params params))
      (refused contract booster-set-param! (problem) (booster-set-param! (booster) key v))))

  (define (bytes-with name value)
    (booster->model-bytes (fit "reg:squarederror" (cons name value) #:rounds 3)))

  (test-case "infinity is right for a parameter that limits a tree: one value for every row"
    (for ([name (in-list '(gamma min_split_loss lambda reg-lambda alpha #:reg_alpha
                                 "min_child_weight"))])
      (with-check-info (['name name])
        (define scores (predict (fit "reg:squarederror" (cons name +inf.0)) dm))
        (check-true (andmap rational? scores))
        (check-true (apply = scores))
        (check-not-exn (lambda () (booster-set-param! (booster) name +inf.0))))))

  (test-case "infinity is refused for every other parameter, and -inf.0 and NaN for all"
    (define infinite "this parameter cannot be infinite")
    (for ([name (in-list '(eta learning-rate #:learning_rate "base_score" max_delta_step
                               scale_pos_weight huber_slope subsample max_depth))])
      (refused-value name +inf.0 infinite)
      (refused-value name -inf.0 infinite))
    (refused-value 'gamma -inf.0 infinite)
    (for ([name (in-list '(eta gamma subsample max_delta_step))])
      (refused-value name +nan.0 "a parameter cannot be NaN"))
    (refused contract train ("#:params" "(eta . +inf.0): this parameter cannot be infinite")
             (train dm #:params '((eta . +inf.0))))
    (for ([(eta problem) (in-hash (hash +inf.0 infinite
                                        -inf.0 infinite
                                        +nan.0 "a parameter cannot be NaN"
                                        (expt 10 400) "the number has no finite float"))])
      (refused contract train ("#:eta" problem) (train dm #:eta eta))
      (refused contract cv ("#:eta" problem) (cv dm #:eta eta)))
    (refused contract xgb-regressor-fit ("#:learning-rate" "rational?")
             (xgb-regressor-fit X numbers #:learning-rate +inf.0)))

  (test-case "an exact integer is its float, however large"
    (for ([n (in-list (list 5 (expt 2 63) (- (expt 2 64) 1) (expt 10 30)))])
      (check-equal? (bytes-with 'lambda n) (bytes-with 'lambda (exact->inexact n))))
    (check-not-equal? (bytes-with 'lambda (expt 10 30)) (bytes-with 'lambda (expt 10 18)))
    (for ([n (in-list (list (expt 10 400) (- (expt 10 400)) (/ (expt 10 400) 3)))])
      (refused-value 'gamma n "the number has no finite float")
      (refused-value 'expectile_alpha (list 0.1 n) "a number has no finite float")))

  (test-case "an objective with alphas cannot be set by itself, as XGBoost forgets the alphas"
    (for ([(objective alpha) (in-hash (hash "reg:expectileerror" "expectile_alpha"
                                            "reg:quantileerror" "quantile_alpha"))])
      (define b (booster))
      (booster-set-param! b alpha '(0.1 0.9))
      (check-exn (regexp (string-append "^booster-set-param!: .*" alpha))
                 (lambda () (booster-set-param! b 'objective objective)))))

  (test-case "what is not a list of two or more numbers"
    (define-syntax-parse-rule (refused-params params pattern)
      (begin
        (refused contract train ("the #:params argument of" pattern) (train dm #:params params))
        (refused contract cv ("the #:params argument of" pattern) (cv dm #:params params))
        (refused contract xgb-regressor-fit ("the #:params argument of" pattern)
                 (xgb-regressor-fit X numbers #:params params))))
    (refused-params (list (list 'max_depth 3)) "(max_depth 3) is a list; write (max_depth . 3)")
    (refused-params '((expectile_alpha . (0.5))) "is a list; write (expectile_alpha . 0.5)")
    (refused-params '((expectile_alpha (0.1 0.9))) "is a list; write (expectile_alpha 0.1 0.9)")
    (for ([wrong (in-list '((0.1 high) (0.1 "0.9") (0.1 #t) (0.1 1+2i) (0.1 . 0.9) ()
                            #(0.1 0.9)))])
      (define entry (cons 'expectile_alpha wrong))
      (refused-params (list entry)
                      (format "~s is not a name paired with a string, symbol, number, boolean or ~a"
                              entry "list of two or more numbers"))
      (refused contract booster-set-param!
               ("param-value/c" "expected a string, symbol, keyword, number, boolean or list of")
               (booster-set-param! (booster) 'expectile_alpha wrong)))
    (refused contract booster-set-param! ("param-value/c" "(0.1) is a list; write 0.1")
             (booster-set-param! (booster) 'eta '(0.1)))
    (refused contract train ("#:eta" "(0.1) is a list; write 0.1") (train dm #:eta '(0.1))))

  (define (check-errors objective params pattern #:labels [labels numbers])
    (define all (list* '(verbosity . 0) (cons 'objective objective) params))
    (define data (dmatrix X #:labels labels))
    (for ([(who run) (in-hash (hash 'train (lambda () (train data #:params all))
                                    'cv (lambda () (cv data #:params all))
                                    'xgb-regressor-fit
                                    (lambda () (xgb-regressor-fit X labels #:params all))))])
      (with-check-info (['params params])
        (check-exn (regexp (format "^~a: .*~a" who (regexp-quote pattern))) run))))

  (test-case "the alphas of reg:expectileerror"
    (check-errors "reg:expectileerror" '() "expectile_alpha")
    (define range "expectile alpha must be in the range [0.0, 1.0]")
    (define infinite "this parameter cannot be infinite")
    (for ([(alpha pattern) (in-hash (hash '(0.5 1.5) range
                                          '(-0.5 0.5) range
                                          1.5 range
                                          '(0.1 +nan.0) "a parameter cannot be NaN"
                                          '(0.1 +inf.0) infinite
                                          '(-inf.0 0.1) infinite))])
      (check-errors "reg:expectileerror" (list (cons 'expectile_alpha alpha)) pattern))
    (check-errors "reg:expectileerror" '((expectile_alpha . (0.9 0.1)))
                  "expectile alpha must be sorted in ascending order"))

  (test-case "a label of reg:squaredlog1perror is greater than -1"
    (for ([label (in-list '(-1 -1.5))])
      (check-errors "reg:squaredlog1perror" '()
                    "label must be greater than -1"
                    #:labels (cons label (cdr numbers)))))

  (test-case "a list for a parameter that takes no list of numbers"
    (for ([(name value) (in-hash (hash 'learning_rate '(0.1 0.2)
                                       'max_depth '(2 3)
                                       'monotone_constraints '(1.5 0 0)
                                       'max_bin '(16 32)))])
      (check-errors "reg:squarederror" (list (cons name value)) (symbol->string name))))

  ;; XGBoost's loss for one row, without the constant.
  (define ((loss label) mean log-variance)
    (* 1/2 (+ log-variance (/ (expt (- label mean) 2) (exp log-variance)))))

  (define ((derivative f h) x)
    (/ (- (f (+ x h)) (f (- x h))) (* 2 h)))

  ;; The step of one round from `margins`, where one feature with one value leaves no split:
  ;; for each output, -G / (H + lambda).
  (define (step margins labels #:weights [weights #f] #:lambda [penalty 0])
    (define data
      (dmatrix (for/list ([_ (in-list labels)]) '(0))
               #:labels labels #:weights weights #:base-margin margins))
    (define model
      (fit "reg:normal" (cons 'lambda penalty) '(eta . 1) '(min_child_weight . 0)
           #:data data #:rounds 1))
    (map - (first (predict model data #:output 'margin)) (first margins)))

  (define points '((0 0 1) (2 1 0.5) (-1 -0.5 0.5) (0.5 2 -1) (0 -1 3) (0 3 0.5)))

  ;; The curvature of the logarithm of the variance is not the second derivative, R/2 with
  ;; R = (y-m)^2/exp(lv), but (1+2R)/6, which bounds the step. As G = (1-R)/2, it is 1/2 - 2G/3.
  (define (gradient+hessian point)
    (match-define (list mean log-variance label) point)
    (define (by-mean m) ((loss label) m log-variance))
    (define (by-log-variance lv) ((loss label) mean lv))
    (define slope ((derivative by-log-variance 1e-4) log-variance))
    (list (list ((derivative by-mean 1e-4) mean)
                ((derivative (derivative by-mean 1e-3) 1e-3) mean))
          (list slope (- 1/2 (* 2/3 slope)))))

  (test-case "the derivatives of reg:normal are those of its loss"
    (for ([point (in-list points)])
      (match-define (list mean log-variance label) point)
      (define margins (list (list mean log-variance)))
      (define free (step margins (list label)))
      (define penalized (step margins (list label) #:lambda 1))
      (with-check-info (['point point])
        (for ([s (in-list free)]
              [p (in-list penalized)]
              [expected (in-list (gradient+hessian point))])
          (define hessian (/ p (- s p)))
          (check-near (list (- (* s hessian)) hessian) expected 1e-3)))))

  (test-case "a leaf of reg:normal divides the weighted sums of the derivatives"
    (define weights '(1 2 0.5 1 3 1))
    (define labels '(1 3 0 1.5 1 -1))
    (define same-margin (for/list ([_ (in-list labels)]) '(0.5 1)))
    (define derivatives
      (for/list ([y (in-list labels)]) (gradient+hessian (list 0.5 1 y))))
    (define (total output part)
      (for/sum ([weight (in-list weights)] [by-output (in-list derivatives)])
        (* weight (part (output by-output)))))
    (check-near (step same-margin labels #:weights weights)
                (for/list ([output (in-list (list first second))])
                  (- (/ (total output first) (total output second))))
                1e-3)))
