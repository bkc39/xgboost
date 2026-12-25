#lang racket/base

;; Wrong folds, and callbacks that need the one model of `train`, are refused by `cv` or
;; by the callback.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector)
           (only-in racket/list range)
           rackunit
           "../main.rkt"
           "fixtures.rkt"
           "refusal.rkt")

  (define rows
    (for/list ([i (in-range 10)]) (list (exact->inexact i) (exact->inexact (modulo i 3)))))
  (define ys (range 10))
  (define dm (dmatrix rows #:labels ys))
  (define ranking (dmatrix rows #:labels '(0 1 0 1 0 1 0 1 0 1) #:group '(4 3 3)))
  (define in-folds "the #:folds argument of")

  (define-check (check-folds-refused X folds patterns)
    (check-refused 'contract 'cv (cons in-folds patterns)
                   (lambda () (cv X #:folds folds #:verbosity 0))))

  (test-case "there are from 2 folds to one for each row or query"
    (for ([k (in-list '(0 1 11))])
      (check-folds-refused dm k (list (format "~a folds for 10 rows" k))))
    (for ([k (in-list '(1 4))])
      (check-folds-refused ranking k (list (format "~a folds for 3 queries" k))))
    (refused contract cv (in-folds "9 folds for 5 rows")
             (cv (f32vector 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0) #:ncol 2 #:labels '(1 2 3 4 5)
                 #:folds 9))
    (for ([folds (in-list (list "3" #f 2.5 -1 '() (vector '(0) '(1)) '((0) . #(1))))])
      (check-folds-refused dm folds
                           '("expected a number of folds, or a list with the rows of each"))))

  (test-case "the three folds that are the default need three rows or queries"
    (define missing "#:folds is missing: 3 folds for 2 ")
    (refused contract cv (missing "rows") (cv '((1.0) (2.0)) #:labels '(1 2)))
    (refused contract cv (missing "queries")
             (cv (dmatrix rows #:labels ys #:group '(5 5)) #:verbosity 0)))

  (test-case "a given fold has rows of the data to train on and to test"
    (define whole (range 10))
    (for ([(fold problem)
           (in-hash
            (hash '(3 10) "has 10 among those to test, which is not a row from 0 to 9"
                  '(3 -1) "has -1 among those to test"
                  '(3 "a") "has \"a\" among those to test"
                  '#(1.0) "has 1.0 among those to test"
                  '(3 4 3) "has row 3 twice"
                  '() "has no rows to test"
                  whole "tests every row, which leaves none to train on"
                  '((1 10) 2) "has 10 among those to train on"
                  '((1 2) 10) "has 10 among those to test"
                  '(() 1 2) "has no rows to train on"
                  '((1 2)) "has no rows to test"
                  5 "is not a list or vector of the rows to test, or a pair"
                  "0" "is not a list or vector of the rows to test, or a pair"))])
      (check-folds-refused dm (list '(0 1) fold) (list (string-append "fold 1 " problem)))))

  (test-case "a repeated or shared row is allowed in a pair"
    (check-equal? (length (cv-result-scores (cv dm #:folds '(((0 0 1 2) . (2 2 3))) #:verbosity 0)))
                  4))

  (test-case "stratified folds are drawn, by the classes of rows"
    (refused contract cv ("#:stratified?" "#:folds has them")
             (cv dm #:folds '((0 1) (2 3)) #:stratified? #t))
    (refused contract cv ("#:stratified?" "X is ranking data")
             (cv ranking #:folds 3 #:stratified? #t))
    (check-equal? (length (cv-result-folds
                           (cv dm #:folds '((0 1) (2 3)) #:stratified? #f #:verbosity 0)))
                  2))

  (test-case "stratified folds need class numbers, and a class for every fold"
    (define (stratify labels #:folds [k 3])
      (cv rows #:labels labels #:stratified? #t #:folds k #:verbosity 0))
    (define not-classes "#:stratified? needs labels that are the numbers of classes, from 0")
    (refused read cv (not-classes "label: 1.5" "row: 1") (stratify '(0 1.5 0 1 0 1 0 1 0 1)))
    (refused read cv (not-classes "label: -1.0" "row: 9") (stratify '(0 1 0 1 0 1 0 1 0 -1)))
    (refused read cv
             ("#:stratified? needs a class with a row for every fold" "folds: 5" "largest class: 2"
                                                                      "its rows: 4")
             (stratify '(0 1 2 0 1 2 0 1 2 2) #:folds 5))
    (refused read cv ("#:stratified? needs a label for each row" "labels: 0" "rows: 10")
             (cv (dmatrix rows) #:stratified? #t)))

  (test-case "a given fold does not split a query, or change the order of its rows"
    (define splits "#:folds has a fold that splits a query")
    (define (given . folds)
      (cv ranking #:folds folds #:verbosity 0))
    (refused read cv (splits "fold: 0" "query: 1" "rows of the query: '(4 5 6)") (given '(4 5)))
    (refused read cv (splits "fold: 1" "query: 0") (given '(4 5 6) '(7 8 9 1 2 3)))
    (refused read cv (splits "query: 2") (given '(8 7 9)))
    (refused read cv (splits "query: 1") (given '(4 5 7 8 9 6)))
    (refused read cv (splits "query: 0") (given '((0 1 2) . (4 5 6)))))

  (test-case "ranking data has a weight for each query, or none"
    (define data (dmatrix rows #:labels '(0 1 0 1 0 1 0 1 0 1) #:group '(5 5) #:weights '(1 2)))
    (dmatrix-set-group! data '(4 3 3))
    (refused read cv ("X is ranking data, whose weights" "weights: 2" "queries: 3")
             (cv data #:verbosity 0))
    (define by-row (dmatrix rows #:labels '(0 1 0 1 0 1 0 1 0 1) #:weights (range 10)))
    (dmatrix-set-group! by-row '(4 3 3))
    (refused read cv ("X is ranking data, whose weights" "weights: 10" "queries: 3")
             (cv by-row #:verbosity 0)))

  (test-case "a query without rows is not a fold"
    (define data (dmatrix rows #:labels '(0 1 0 1 0 1 0 1 0 1) #:group '(5 0 5)))
    (refused read cv ("a fold drawn from the queries has no rows" "fold: 1" "queries: '(1)")
             (cv data #:shuffle? #f #:verbosity 0)))

  (test-case "callbacks that save the one model are refused before round 0"
    (define updates 0)
    (define counting
      (training-callback #:before-iteration
                         (lambda (_models _round _scores) (set! updates (add1 updates)))))
    (define (cv-with callback)
      (cv dm #:rounds 2 #:verbosity 0 #:callbacks (list counting callback)))
    (refused read early-stopping ("#:save-best?" "cv has a model for each fold" "folds: 3")
             (cv-with (early-stopping #:rounds 1 #:save-best? #t)))
    (call-with-temporary-directory
     (lambda (dir)
       (refused read training-checkpoint ("cv has a model for each fold" "folds: 3")
                (cv-with (training-checkpoint dir)))
       (check-equal? (directory-list dir) '())))
    (check-equal? updates 0))

  (test-case "a hook of cv returns no model"
    (refused read cv ("#:after-training returned a model" "folds: 3")
             (cv dm #:verbosity 0 #:callbacks (list (training-callback #:after-training car)))))

  (test-case "a metric function is that of every fold, and of every round"
    (define (score-with metric-fn #:rounds [rounds 2])
      (cv dm #:folds '((0 1) (2 3 4)) #:rounds rounds #:verbosity 0 #:metric-fn metric-fn))
    (define ((named-by name) _predictions data)
      (cons (name data) 1.0))
    (refused read cv ("gave the folds different metrics" "fold: 1" "round: 0")
             (score-with (named-by (lambda (data) (if (= (dmatrix-rows data) 3) "b" "a")))))
    (refused read cv ("#:metric-fn returned a metric twice, or one that XGBoost computes")
             (score-with (named-by (lambda (_data) "rmse"))))
    (define calls 0)
    (refused read cv ("changed the metrics after round 0" "round: 1")
             (score-with (named-by (lambda (_data)
                                     (set! calls (add1 calls))
                                     (if (> calls 4) "b" "a")))))
    (refused contract cv ("the #:metric-fn argument of") (score-with (lambda (_ps _dm) 1.0))))

  (test-case "early stopping needs a metric"
    (define params '((disable_default_eval_metric . 1) (verbosity . 0)))
    (check-equal? (cv-result-scores (cv dm #:params params #:rounds 2)) '())
    (refused read cv ("#:early-stopping-rounds has no metric to go by" "rounds: 5")
             (cv dm #:params params #:early-stopping-rounds 5)))

  (test-case "the options that cv has with train are checked alike"
    (refused contract cv ("#:labels is missing") (cv rows))
    (refused contract cv ("the #:labels argument of" "3 values for 10 rows")
             (cv rows #:labels '(1 2 3)))
    (refused contract cv ("the #:labels argument of" "X is a DMatrix") (cv dm #:labels ys))
    (refused contract cv ("the #:early-stopping-rounds argument of")
             (cv dm #:early-stopping-rounds 0))
    (refused contract cv ("the #:random-state argument of") (cv dm #:random-state (expt 2 31)))
    (refused contract cv ("the #:random-state argument of") (cv dm #:random-state -1))
    (refused contract cv ("the #:verbose-eval argument of") (cv dm #:verbose-eval 0))
    (refused read cv ("X has an element" "row: 1") (cv '((1.0) ("a") (2.0)) #:labels '(1 2 3)))
    (refused read cv ("the gradient has an element that is not a real number")
             (cv dm #:verbosity 0 #:objective-fn (lambda (_margins _dm) (values '("a") '(1.0)))))))
