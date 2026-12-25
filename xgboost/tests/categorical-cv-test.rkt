#lang racket/base

;; Cross-validation of tables with columns of text.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict dict-keys dict-ref in-dict)
           (only-in racket/list range)
           (only-in racket/match match-lambda)
           rackunit
           (prefix-in foreign: "../foreign.rkt")
           "../main.rkt"
           "categorical-table.rkt"
           "python-fixture.rkt")

  (define table (columns->table toy))
  (define small '((min_child_weight . 0) (lambda . 0) (verbosity . 0)))

  ;; The second does not train on "red".
  (define folds '((0 5 9) (0 3 7 10) (2 4 6 11)))

  (define (cross-validate X
                          #:labels [labels toy-labels]
                          #:categorical [categorical #f]
                          #:unseen-category [unseen-category 'error]
                          #:params [params '()]
                          #:callbacks [callbacks '()])
    (cv X
        #:labels (if (dmatrix? X) #f labels)
        #:categorical categorical
        #:unseen-category unseen-category
        #:params (append params small)
        #:rounds 3
        #:folds folds
        #:keep-models? #t
        #:callbacks callbacks))

  (define (model-bytes result)
    (map booster->model-bytes (cv-result-models result)))

  (define all-colors '(("color" "blue" "green" "red")))

  (test-case "a table with text has the scores and models of the DMatrix made of it"
    (define dtrain (dmatrix table #:labels toy-labels #:categorical #t))
    (define expected (cross-validate dtrain))
    (for ([X (in-list (cons table
                            (for/list ([dtype (in-list '(string categorical))])
                              (columns->dataframe toy dtype))))]
          #:when #t
          [categorical (in-list (list #t '("color") all-colors))])
      (define result (cross-validate X #:categorical categorical))
      (check-equal? (cv-result-scores result) (cv-result-scores expected))
      (check-equal? (model-bytes result) (model-bytes expected))
      (for ([model (in-list (cv-result-models result))]
            [by-matrix (in-list (cv-result-models expected))])
        (check-equal? (booster-categories model) all-colors)
        (check-equal? (predict model table) (predict by-matrix dtrain)))))

  (test-case "a value that is not among the categories is an error, or missing"
    (define known '(("color" "red" "blue")))
    (check-exn #rx"^cv: X has a column with values that are not among its categories.*\"green\""
               (lambda () (cross-validate table #:categorical known)))
    (define result (cross-validate table #:categorical known #:unseen-category 'missing))
    (define without-green
      (for/list ([color (in-list colors)])
        (if (equal? color "green") +nan.0 color)))
    (define expected
      (cross-validate (columns->table `(("color" ,@without-green) ("size" ,@sizes)))
                      #:categorical known))
    (check-equal? (cv-result-scores result) (cv-result-scores expected))
    (check-equal? (model-bytes result) (model-bytes expected))
    (check-equal? (map booster-categories (cv-result-models result)) (list known known known)))

  (test-case "text is an error unless it is asked for"
    (check-exn #rx"^cv: X has a column that is not numeric; #:categorical #t"
               (lambda () (cross-validate table))))

  (test-case "hooks get models that read the table"
    (define predicted '())
    (define (predict-all models _round _scores)
      (set! predicted
            (cons (for/list ([model (in-list models)]) (predict model table)) predicted))
      (= (length predicted) 2))
    (define (check-before models)
      (check-equal? (map booster-categories models) (list all-colors all-colors all-colors)))
    (define result
      (cross-validate table
                      #:categorical #t
                      #:callbacks (list (training-callback #:before-training check-before
                                                           #:after-iteration predict-all))))
    (define codes (columns->codes toy all-colors))
    (check-equal? (reverse predicted)
                  (for/list ([rounds (in-list '(1 2))])
                    (for/list ([model (in-list (cv-result-models result))])
                      (predict model codes #:validate-features? #f
                               #:iteration-range (cons 0 rounds))))))

  ;; XGBoost has one source of random numbers, and a booster seeds it when it is first
  ;; configured, which in Python is its first round.
  (test-case "sampled rows are those of boosters whose first round is their first use"
    (define dtrain (dmatrix table #:labels toy-labels #:categorical #t))
    (define boosters
      (for/list ([test (in-list folds)])
        (define part (dmatrix-slice dtrain (remove* test (range 12))))
        (define b (foreign:booster-create (list part)))
        (foreign:booster-set-feature-info! b "feature_type" '("c" "float"))
        (for ([(key value) (in-dict (cons '(subsample . 0.5) small))])
          (booster-set-param! b key value))
        (cons b part)))
    (for* ([round (in-range 3)] [(b part) (in-dict boosters)])
      (foreign:booster-update-one-iter! b round part))
    (define codes (columns->codes toy all-colors))
    (define result (cross-validate table #:categorical #t #:params '((subsample . 0.5))))
    (check-equal? (map (lambda (model) (predict model table)) (cv-result-models result))
                  (map (lambda (b) (predict b codes)) (dict-keys boosters))))

  (test-case "the scores are those of Python for the pandas categoricals"
    (for ([name (in-list categorical-fixture-names)])
      (define fixture (read-categorical-fixture name))
      (define python (fixture-ref fixture 'cv 'scores))
      (define result
        (cv (columns->table (fixture-ref fixture 'train))
            #:labels (fixture-ref fixture 'labels)
            #:categorical (map car (fixture-ref fixture 'categories))
            #:params (cons '(verbosity . 0) (fixture-params fixture))
            #:rounds (fixture-value fixture 'rounds)
            #:folds (map (match-lambda
                           [`((train . ,train-rows) (test . ,test-rows)) (cons train-rows test-rows)])
                         (fixture-ref fixture 'cv 'folds))
            #:keep-models? #t))
      (check-equal? (dict-keys (cv-result-scores result)) (dict-keys python))
      (for ([(key scores) (in-dict python)])
        (check-false (python-difference (format "~a cv ~a" name key)
                                        scores
                                        (dict-ref (cv-result-scores result) key)
                                        #:position "round")))
      (for ([model (in-list (cv-result-models result))])
        (check-equal? (booster-categories model) (fixture-ref fixture 'categories))))))
