#lang racket/base

;; Parameters that XGBoost takes, and that would leave a model without use.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list make-list remove-duplicates)
           (only-in racket/math infinite? nan?)
           rackunit
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-serialize-to-bytes
                               booster-set-params!
                               booster-update-one-iter!))
           "../main.rkt"
           "refusal.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))
  (define labels (for/list ([i (in-range 24)]) (add1 (modulo (* 5 i) 7))))
  (define quiet '(("verbosity" . "0") ("nthread" . "1") ("max_depth" . "2")))

  (define (data #:base-margin [base-margin #f])
    (define dm (dmatrix rows #:labels labels #:base-margin base-margin))
    (dmatrix-set-label-lower-bound! dm labels)
    (dmatrix-set-label-upper-bound! dm labels)
    dm)

  (define (fit #:rounds [rounds 2] #:data [dm (data)] . params)
    (train dm #:rounds rounds #:params (append params quiet)))

  (define (new-booster . params)
    (define b (booster))
    (booster-set-params! b (append params quiet))
    b)

  (define (check-unchanged b thunk)
    (define bytes (foreign:booster-serialize-to-bytes b))
    (define predictions (predict b rows))
    (thunk)
    (check-equal? (foreign:booster-serialize-to-bytes b) bytes)
    (check-equal? (predict b rows) predictions))

  (define (finite? numbers)
    (for/and ([n (in-list numbers)]) (not (or (nan? n) (infinite? n)))))

  ;; What XGBoost trains when it is called directly.
  (define (check-as-direct own-params #:data [make data])
    (define params (append own-params quiet))
    (define direct (booster))
    (foreign:booster-set-params! direct params)
    (define dm (make))
    (for ([round (in-range 2)])
      (foreign:booster-update-one-iter! direct round dm))
    (define b (booster))
    (booster-set-params! b params)
    (define again (make))
    (for ([round (in-range 2)])
      (booster-update-one-iter! b round again))
    (check-equal? (foreign:booster-serialize-to-bytes b) (foreign:booster-serialize-to-bytes direct))
    (check-equal? (predict (train (make) #:rounds 2 #:params params) (make)) (predict direct dm)))

  (define tree-problem
    (list "num_trees is the number of trees that the model has, and it has none"
          "set num_parallel_tree"))

  (test-case "a model without trees takes no number of them"
    (for ([value (in-list '(4 "3" -1))])
      (define problem (append tree-problem (list (format "num_trees: ~a" value))))
      (define without-rounds (fit #:rounds 0))
      (for ([b (in-list (list (booster) without-rounds))])
        (check-refused 'read 'booster-set-param! problem
                       (lambda () (booster-set-param! b "num_trees" value))))
      (check-pred bytes? (booster->bytes without-rounds))
      (for ([rounds (in-list '(0 2))])
        (check-refused 'read 'train problem
                       (lambda () (fit #:rounds rounds (cons 'num_trees value)))))
      (check-refused 'read 'cv problem
                     (lambda ()
                       (cv (dmatrix rows #:labels labels) #:rounds 1
                           #:params (list* (cons 'num_trees value) quiet))))))

  (test-case "0 trees, and any number for a model with rounds, change nothing"
    (define plain (fit))
    (check-equal? (predict (fit '(num_trees . 0)) rows) (predict plain rows))
    (define without-rounds (fit #:rounds 0))
    (booster-set-param! without-rounds "num_trees" "0")
    (check-pred bytes? (booster->bytes without-rounds))
    (define config (booster-config plain))
    (for ([value (in-list '(0 3 7))])
      (define b (fit))
      (booster-set-param! b "num_trees" value)
      (check-equal? (predict (bytes->booster (booster->bytes b)) rows) (predict plain rows)))
    (define configured (booster))
    (booster-set-config! configured config)
    (booster-update-one-iter! configured 0 (data))
    (check-equal? (booster-boosted-rounds (bytes->booster (booster->bytes configured))) 1))

  (define infinite "this parameter cannot be infinite")
  (define not-a-number "a parameter cannot be NaN")
  (define no-float "the number has no finite float")

  (define (check-refused-value key value problem)
    (define pair (cons key value))
    (check-refused 'contract 'booster-set-param! (list problem)
                   (lambda () (booster-set-param! (booster) key value)))
    (check-refused 'contract 'train (list "#:params" problem)
                   (lambda () (fit pair)))
    (check-refused 'contract 'cv (list "#:params" problem)
                   (lambda () (cv (dmatrix rows #:labels labels) #:params (list pair)))))

  (test-case "infinity and NaN are refused as texts, as they are as numbers"
    (for ([key (in-list '(eta "base_score" max_delta_step lambda))])
      (for ([value (in-list '("nan" "NaN" "NAN" "-nan" " nan " "nan(1)" nan #:NaN))])
        (check-refused-value key value not-a-number))
      (for ([value (in-list '("-inf" "-Infinity" "-INF"))])
        (check-refused-value key value infinite))
      (check-refused-value key "1e999" no-float))
    (for ([value (in-list '("inf" "Inf" "+inf" "infinity" "Infinity" inf #:inf))])
      (check-refused-value 'eta value infinite)
      (check-refused-value "base_score" value infinite)))

  (test-case "a list with one of them is refused, as a list and as a text"
    (for ([(value problem) (in-hash (hash '(0.1 +nan.0) not-a-number
                                          '(0.1 +inf.0) infinite
                                          "[0.1, nan]" not-a-number
                                          "(0.1,inf)" infinite
                                          "[0.1, 1e999]" no-float))])
      (check-refused-value "quantile_alpha" value problem)))

  (test-case "other texts are what they were"
    (check-as-direct `(("objective" . "reg:quantileerror") ("quantile_alpha" . "[0.1, 0.9]")))
    (for ([value (in-list '("1e-3" "0.5" ".5" "1." "1E0" "0.1"))])
      (check-as-direct `(("eta" . ,value) ("seed" . "3"))))
    (for ([param (in-list '(("interaction_constraints" . "[[0, 1]]")
                            ("monotone_constraints" . "(1,-1)")
                            ("a_note" . "the mean is nan")
                            ("another" . "info")
                            ("a_path" . "/tmp/inf")
                            ("a_name" . "nancy")
                            ("empty" . "")))])
      (check-as-direct (list param))))

  (test-case "a limit may be infinite, as a text too"
    (for* ([key (in-list '("gamma" "min_split_loss" "lambda" "reg_lambda" "alpha" "reg_alpha"
                                   "min_child_weight"))]
           [value (in-list '("inf" "+Infinity" "INF"))])
      (check-as-direct (list (cons key value)))
      (check-equal? (predict (fit (cons key value)) rows) (predict (fit (cons key +inf.0)) rows))))

  (define aft '(objective . "survival:aft"))
  (define logarithm-problem
    "the objective \"survival:aft\" takes the logarithm of base_score, which must be above 0")

  (test-case "survival:aft refuses a first score that has no logarithm"
    (for ([base (in-list '(-1 0 -0.5 "-2" "[-1]"))])
      (define params (list aft (cons 'base_score base)))
      (define (check who thunk)
        (check-refused 'read who (list logarithm-problem "base_score: ") thunk))
      (for ([rounds (in-list '(0 2))])
        (check 'train (lambda () (apply fit #:rounds rounds params)))
        (check 'train (lambda () (apply fit #:rounds rounds (reverse params)))))
      (check 'booster-update-one-iter!
             (lambda () (booster-update-one-iter! (apply new-booster params) 0 (data))))
      (define b (fit aft))
      (check-unchanged
       b
       (lambda ()
         (check 'booster-set-param! (lambda () (booster-set-param! b "base_score" base)))
         (check 'train (lambda () (train (data) #:from b #:rounds 1 #:params params))))))
    (define squared (fit '(base_score . -1)))
    (check-unchanged
     squared
     (lambda ()
       (check-refused 'read 'booster-set-param! (list logarithm-problem "base_score: -1")
                      (lambda () (booster-set-param! squared "objective" "survival:aft"))))))

  (test-case "survival:aft takes any score above 0, and with base margins it needs none"
    (define offsets (for/list ([i (in-range 24)]) (/ i 24)))
    (for ([base (in-list '("1e-30" "0.5" "1" "1e6"))])
      (check-as-direct (list '("objective" . "survival:aft") (cons "base_score" base))))
    (for ([base (in-list '("0" "-1"))])
      (define params (list '("objective" . "survival:aft") (cons "base_score" base)))
      (define (with-margins)
        (data #:base-margin offsets))
      (check-as-direct params #:data with-margins)
      (define b (train (with-margins) #:rounds 2 #:params params))
      (check-true (finite? (predict b (with-margins))))
      (check-pred booster? (train (with-margins) #:from b #:rounds 1 #:params params))
      (booster-set-param! b "base_score" 1)
      (check-true (finite? (predict b rows)))))

  (test-case "a model of base margins takes a first score that has no logarithm"
    (define (margins)
      (data #:base-margin (make-list 24 0.5)))
    (define (same-as-before b use!)
      (define before (predict b (margins)))
      (use!)
      (check-equal? (predict b (margins)) before))
    (define b (fit aft #:data (margins)))
    (same-as-before b (lambda () (booster-set-param! b "base_score" 0)))
    (define later (fit aft #:data (margins)))
    (define more
      (train (margins) #:from later #:rounds 1 #:params (list* aft '(base_score . 0) quiet)))
    (check-equal? (booster-boosted-rounds more) 3)
    (check-true (finite? (predict more (margins))))
    (booster-update-one-iter! later 2 (data))
    (check-refused 'read 'booster-set-param! (list logarithm-problem "base_score: 0")
                   (lambda () (booster-set-param! later "base_score" 0))))

  (test-case "other objectives take the first scores that they took"
    (for ([objective (in-list '("reg:squarederror" "count:poisson" "reg:tweedie" "reg:normal"))]
          #:when #t
          [base (in-list '("-1" "0"))])
      (check-as-direct (list (cons "objective" objective) (cons "base_score" base)))))

  (define linear '(booster . "gblinear"))
  (define lambda-problem
    "the booster gblinear cannot learn with an infinite lambda; give a finite one")

  (test-case "gblinear refuses an infinite lambda, and keeps its model"
    (for* ([key (in-list '("lambda" #:reg-lambda))]
           [value (in-list '(+inf.0 "inf"))]
           [updater (in-list '("shotgun" "coord_descent"))])
      (define params (list linear (cons 'updater updater) (cons key value)))
      (define (check who thunk)
        (check-refused 'read who (list lambda-problem "lambda: +inf.0") thunk))
      (for ([rounds (in-list '(0 2))])
        (check 'train (lambda () (apply fit #:rounds rounds params))))
      (check 'booster-update-one-iter!
             (lambda () (booster-update-one-iter! (apply new-booster params) 0 (data))))
      (define b (fit linear (cons 'updater updater)))
      (check-unchanged b
                       (lambda ()
                         (check 'booster-set-param! (lambda () (booster-set-param! b key value)))))))

  (test-case "gblinear takes other limits, and gbtree an infinite lambda"
    (for ([param (in-list '(("alpha" . "inf") ("lambda" . "1e30") ("lambda" . "0")))])
      (check-as-direct (list '("booster" . "gblinear") '("updater" . "coord_descent") param)))
    (define b (fit))
    (booster-set-param! b "lambda" +inf.0)
    (booster-update-one-iter! b 2 (data))
    (check-true (finite? (predict b rows))))

  (test-case "with process_type update a model predicts from the trees that its rounds have updated"
    (define dm (data))
    (define b (fit #:rounds 3))
    (define (start-of model)
      (predict (booster-slice model 0 1) rows))
    (define before (predict b rows))
    (define refreshed (bytes->booster (booster->bytes b)))
    (booster-set-params! refreshed '((process_type . "update") (updater . "refresh")))
    (check-equal? (booster-boosted-rounds refreshed) 0)
    (check-equal? (length (remove-duplicates (predict refreshed rows))) 1)
    (booster-update-one-iter! refreshed 0 dm)
    (check-equal? (booster-boosted-rounds refreshed) 1)
    (check-equal? (predict refreshed rows) (start-of b))
    (for ([round (in-list '(1 2))])
      (booster-update-one-iter! refreshed round dm))
    (check-equal? (predict refreshed rows) before)
    (define again
      (train dm #:from b #:rounds 3
             #:params (append '((process_type . "update") (updater . "refresh")) quiet)))
    (check-equal? (predict again rows) before)))
