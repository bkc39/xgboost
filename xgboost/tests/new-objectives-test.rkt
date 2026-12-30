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

  (define (shape-of model)
    (predictions-shape (predict model dm #:as 'predictions)))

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
    (for ([score (in-list '((1 +nan.0) (1 +inf.0) (1 0.5 3)))])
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

  (test-case "an infinite parameter is right or refused, and none is NaN"
    (define (scores-with name value)
      (predict (fit "reg:squarederror" (cons name value)) '((0 0 0) (1 1 1))))
    (for ([name (in-list '(gamma lambda min_child_weight))])
      (check-true (apply = (scores-with name +inf.0)) (symbol->string name)))
    (check-exn #rx"^train: .*learning_rate" (lambda () (scores-with 'eta -inf.0)))
    (for ([score (in-list '(+inf.0 -inf.0))])
      (check-exn #rx"^train: .*base_score" (lambda () (scores-with 'base_score score))))
    (define problem "a parameter cannot be NaN")
    (for ([name (in-list '(eta gamma subsample max_delta_step))])
      (define params (list (cons name +nan.0)))
      (refused contract train ("#:params" (format "(~a . +nan.0): ~a" name problem))
               (train dm #:params params))
      (refused contract cv (problem) (cv dm #:params params))
      (refused contract xgb-regressor-fit (problem) (xgb-regressor-fit X numbers #:params params))
      (refused contract booster-set-param! (problem) (booster-set-param! (booster) name +nan.0)))
    (refused contract train ("#:eta" problem) (train dm #:eta +nan.0))
    (refused contract cv ("#:eta" problem) (cv dm #:eta +nan.0)))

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
               ("param-value/c" "expected a string, symbol, keyword, number, boolean or list of two")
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
    (for ([alpha (in-list '((0.5 1.5) (-0.5 0.5) 1.5 (0.1 +nan.0) (0.1 +inf.0) (-inf.0 0.1)))])
      (check-errors "reg:expectileerror" (list (cons 'expectile_alpha alpha)) range))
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
