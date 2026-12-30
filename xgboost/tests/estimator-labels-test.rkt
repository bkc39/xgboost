#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/function curry)
           (only-in racket/list append* count last make-list range take)
           (only-in racket/match match match-define)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           "../main.rkt"
           "categorical-table.rkt"
           "estimator-data.rkt"
           "input-kinds.rkt"
           "refusal.rkt")

  (define (row->difference row)
    (match-define (list a _ c) row)
    (- (* 2 a) c))
  (define differences (map row->difference X))
  (define differences-test (map row->difference X-test))
  (define targets (map list numbers differences))
  (define targets-test (map list numbers-test differences-test))

  (define ((labels-of no yes) rows)
    (for/list ([row (in-list rows)])
      (for/list ([target (in-list row)] [limit (in-list '(3 0.5))])
        (if (> target limit) yes no))))
  (define codes (labels-of 0 1))
  (define words (labels-of "no" "yes"))

  (define names (column-names X))

  (define (target-forms rows ys)
    (define target-names '("y0" "y1"))
    (define both (map append rows ys))
    (define all-names (append names target-names))
    (for*/list ([convert (in-list (list rows->table rows->dataframe))]
                [form (in-list (list (cons (convert rows names) ys)
                                     (cons (convert rows names)
                                           (list->vector (map list->vector ys)))
                                     (cons (convert both all-names) target-names)
                                     (cons (convert both all-names) '(y0 y1))
                                     (cons (convert rows names) (convert ys target-names))))])
      form))

  (define (by-column headers rows)
    (map cons headers (apply map list rows)))

  (define (label-forms rows labels)
    (define label-columns (by-column '("y0" "y1") labels))
    (define both (append (by-column names rows) label-columns))
    (define data (rows->table rows names))
    (list (cons data labels)
          (cons data (list->vector (map list->vector labels)))
          (cons data (columns->table label-columns))
          (cons data (columns->dataframe label-columns 'string))
          (cons (columns->table both) '("y0" "y1"))
          (cons (columns->dataframe both 'categorical) '(y0 y1))))

  (define (table-with rows labels)
    (columns->table (append (by-column names rows) (by-column '("y0" "y1") labels))))

  (define (model-bytes result)
    (booster->model-bytes (booster-of result)))

  (define (history result)
    (booster-eval-history (booster-of result)))

  (define (regressor y #:params [params quiet] #:multi-strategy [strategy #f])
    (xgb-regressor-fit X y #:params params #:multi-strategy strategy))

  (define fitted (regressor targets))
  (define classifier (xgb-classifier-fit X (words targets) #:params quiet))

  (define (check-shape predicted columns)
    (check-equal? (length predicted) (length X-test))
    (for ([row (in-list predicted)])
      (check-equal? (length row) columns)
      (check-true (andmap flonum? row))))

  (test-case "a regressor predicts a list for each row, or a number with one target"
    (define three (map (lambda (row) (cons 1 row)) targets))
    (for ([y (in-list (list targets three))] [columns (in-list '(2 3))])
      (check-shape (xgb-regressor-predict (regressor y) X-test) columns)
      (check-shape (xgb-regressor-predict (regressor y #:multi-strategy "multi_output_tree") X-test)
                   columns)
      (check-shape (xgb-regressor-predict (xgb-rf-regressor-fit X y #:params quiet) X-test) columns))
    (define one (xgb-regressor-predict (regressor numbers) X-test))
    (check-true (andmap flonum? one))
    (for ([y (in-list (list (map list numbers)
                            (map vector numbers)
                            (dataset-table '("y") (list numbers))
                            (rows->dataframe (map list numbers) '("y"))))])
      (check-equal? (xgb-regressor-predict (regressor y) X-test) one)))

  (test-case "each target has the model of that target alone"
    (define predicted (xgb-regressor-predict fitted X-test))
    (for ([alone (in-list (list numbers differences))]
          [column (in-list (apply map list predicted))])
      (for ([p (in-list column)]
            [expected (in-list (xgb-regressor-predict (regressor alone) X-test))])
        (check-= p expected 1e-5))))

  (test-case "each label has the model of that label alone"
    (define predicted (xgb-classifier-predict-proba classifier X-test))
    (for ([labels (in-list (apply map list (words targets)))]
          [column (in-list (apply map list predicted))])
      (define alone (xgb-classifier-fit X labels #:params quiet))
      (for ([p (in-list column)]
            [expected (in-list (xgb-classifier-predict-proba alone X-test))])
        (check-= p (last expected) 1e-5))))

  (test-case "a fit with several targets is `train` with them"
    (define weights (for/list ([i (in-range 90)]) (add1 (modulo i 3))))
    (define params '((max_depth . 2) (eta . 0.4) (seed . 0)))
    (define of-train
      (train X #:labels targets #:weights weights #:rounds 7
             #:params (cons '(multi_strategy . "multi_output_tree") params)))
    (define of-fit
      (xgb-regressor-fit X targets #:sample-weight weights #:n-estimators 7
                         #:multi-strategy 'multi_output_tree #:max-depth 2 #:learning-rate 0.4))
    (check-equal? (xgb-regressor-predict of-fit X-test) (predict of-train X-test))
    (check-equal? (~> of-fit booster-of booster-dump length) 7)
    (define labels-train
      (train X #:labels (codes targets) #:weights weights #:rounds 7
             #:params `((objective . "binary:logistic") (scale_pos_weight . 2) ,@params)))
    (define labels-fit
      (xgb-classifier-fit X (words targets) #:sample-weight weights #:n-estimators 7
                          #:max-depth 2 #:learning-rate 0.4 #:scale-pos-weight 2))
    (check-equal? (xgb-classifier-predict-proba labels-fit X-test) (predict labels-train X-test)))

  (test-case "every form of the targets and labels gives the same model"
    (define rows-of-table (rows->table X names))
    (define regressed (model-bytes (xgb-regressor-fit rows-of-table targets #:params quiet)))
    (define classified
      (model-bytes (xgb-classifier-fit rows-of-table (words targets) #:params quiet)))
    (for ([form (in-list (target-forms X targets))])
      (match-define (cons data y) form)
      (check-equal? (model-bytes (xgb-regressor-fit data y #:params quiet)) regressed))
    (for ([form (in-list (label-forms X (words targets)))])
      (match-define (cons data y) form)
      (check-equal? (model-bytes (xgb-classifier-fit data y #:params quiet)) classified)))

  (test-case "a predicted label is the second class where its probability is over 0.5"
    (define probabilities (xgb-classifier-predict-proba classifier X-test))
    (define predicted (xgb-classifier-predict classifier X-test))
    (check-shape probabilities 2)
    (check-equal? predicted
                  (for/list ([row (in-list probabilities)])
                    (for/list ([p (in-list row)]) (if (> p 0.5) "yes" "no"))))
    (check-equal? (count (curry equal? "yes") (append* predicted)) 33)
    (define even
      (xgb-classifier-fit '((1) (1) (1) (1)) '((a b) (b a) (a b) (b a)) #:params quiet))
    (check-equal? (xgb-classifier-predict-proba even '((1))) '((0.5 0.5)))
    (check-equal? (xgb-classifier-predict even '((1))) '((a a))))

  (test-case "the kind of the labels does not change the model"
    (define probabilities (xgb-classifier-predict-proba classifier X-test))
    (define of-codes (xgb-classifier-fit X (codes targets) #:params quiet))
    (check-equal? (xgb-classifier-result-classes of-codes) '(0 1))
    (check-equal? (xgb-classifier-predict-proba of-codes X-test) probabilities)
    (for ([pair (in-list '(("a" "b") (3 7) (-1 0) (f t)))])
      (match-define (list no yes) pair)
      (define renamed (xgb-classifier-fit X ((labels-of no yes) targets) #:params quiet))
      (check-equal? (xgb-classifier-result-classes renamed) pair)
      (check-equal? (xgb-classifier-predict-proba renamed X-test) probabilities)
      (check-equal? (xgb-classifier-predict renamed X-test)
                    (for/list ([row (in-list (xgb-classifier-predict of-codes X-test))])
                      (for/list ([code (in-list row)]) (if (= code 1) yes no))))))

  (test-case "a column with one label is trained, and one column is not several labels"
    (define constant
      (for/list ([label (in-list (map last (words targets)))]) (list label "no")))
    (define result (xgb-classifier-fit X constant #:params quiet))
    (check-equal? (map last (xgb-classifier-predict result X-test)) (make-list 40 "no"))
    (for ([fit-rows (in-list (list xgb-classifier-fit xgb-rf-classifier-fit))])
      (define plain (fit-rows X labels #:params quiet))
      (define nested (fit-rows X (map list labels) #:params quiet))
      (check-equal? (xgb-classifier-result-classes nested) classes)
      (check-equal? (xgb-classifier-predict nested X-test) (xgb-classifier-predict plain X-test))))

  (test-case "a table of labels has a column"
    (define no-rows (dataset-table '("a" "b") '(() ())))
    (define no-columns (columns->dataframe '() 'string))
    (define sentence "a table of labels needs at least one column")
    (for ([fit-rows (in-list (list xgb-regressor-fit xgb-classifier-fit xgb-rf-classifier-fit))]
          [who (in-list '(xgb-regressor-fit xgb-classifier-fit xgb-rf-classifier-fit))])
      (check-refused 'contract who (list "the y argument of" sentence)
                     (lambda () (fit-rows no-rows no-columns)))
      (check-refused 'contract who (list "the #:eval-set argument of" sentence)
                     (lambda ()
                       (fit-rows (columns->table '(("a" 1 2) ("b" 0 1))) '(0 1)
                                 #:eval-set (list (cons no-rows no-columns))))))
    (refused contract dmatrix ("the #:labels argument of" sentence)
             (dmatrix no-rows #:labels no-columns)))

  (define evaluation-set (cons X-test targets-test))

  (define (fit-stopping #:multi-strategy [strategy #f])
    (xgb-regressor-fit X targets
                       #:eval-set (list (cons X-test (map reverse targets-test)))
                       #:max-depth 2
                       #:multi-strategy strategy
                       #:early-stopping-rounds 3
                       #:verbose-eval #f))

  (test-case "a fit that stopped early predicts up to its best round"
    (for ([strategy (in-list '("one_output_per_tree" "multi_output_tree"))])
      (define result (fit-stopping #:multi-strategy strategy))
      (define b (booster-of result))
      (define best (booster-best-iteration b))
      (check-equal? (booster-boosted-rounds b) (+ best 4))
      (check-equal? (xgb-regressor-predict result X-test) (predict b X-test #:iteration-range 'best))
      (check-not-equal? (xgb-regressor-predict result X-test) (predict b X-test))))

  (test-case "every form of an evaluation set gives the same scores"
    (define data (rows->table X names))
    (define (scores set)
      (history (xgb-regressor-fit data targets #:params quiet #:eval-set (list set)
                                  #:verbose-eval #f)))
    (define expected
      (history (xgb-regressor-fit X targets #:params quiet #:eval-set (list evaluation-set)
                                  #:verbose-eval #f)))
    (for ([form (in-list (target-forms X-test targets-test))])
      (check-equal? (scores form) expected))
    (define (label-scores set)
      (history (xgb-classifier-fit data (words targets) #:params quiet #:eval-set (list set)
                                   #:verbose-eval #f)))
    (define expected-of-labels (label-scores (cons data (words targets))))
    (for ([form (in-list (label-forms X (words targets)))])
      (check-equal? (label-scores form) expected-of-labels)))

  ;; With one label for each row, it would be a list of two labels.
  (test-case "two names are columns of an evaluation set of two rows"
    (define rows (take X-test 2))
    (define labels (words (take targets-test 2)))
    (define data (table-with X (words targets)))
    (for ([y (in-list (list '("y0" "y1") (words targets)))])
      (define result
        (xgb-classifier-fit data y #:columns names #:params quiet
                            #:eval-set (list (cons (table-with rows labels) '("y0" "y1"))
                                             (cons (rows->table rows names) labels))
                            #:verbose-eval #f))
      (match-define (list (cons _ of-names) (cons _ of-rows)) (history result))
      (check-equal? of-names of-rows)))

  (test-case "an evaluation set has as many labels for each row as the training data"
    (define set-0 "the #:eval-set argument of")
    (define one-for-two
      "evaluation set \"validation_0\": y has 1 label for each row, the training data 2")
    (define two-for-one
      "evaluation set \"validation_0\": y has 2 labels for each row, the training data 1")
    (for ([fit-rows (in-list (list xgb-regressor-fit xgb-rf-regressor-fit))]
          [who (in-list '(xgb-regressor-fit xgb-rf-regressor-fit))])
      (check-refused 'contract who (list set-0 one-for-two)
                     (lambda () (fit-rows X targets #:eval-set (list (cons X-test numbers-test)))))
      (check-refused 'contract who (list set-0 two-for-one)
                     (lambda () (fit-rows X numbers #:eval-set (list evaluation-set)))))
    (define table (table-with X (codes targets)))
    (refused contract xgb-classifier-fit (set-0 one-for-two)
             (xgb-classifier-fit table '("y0" "y1") #:eval-set (list (cons table "y0"))))
    (refused contract xgb-classifier-fit (set-0 two-for-one)
             (xgb-classifier-fit table "y0" #:columns names
                                 #:eval-set (list (cons table '("y0" "y1")))))
    (refused contract xgb-classifier-fit
             (set-0 "evaluation set \"validation_0\": X has no column named \"z\"")
             (xgb-classifier-fit table '("y0" "y1") #:eval-set (list (cons table '("y0" "z")))))
    (refused contract xgb-regressor-fit
             (set-0 "evaluation set \"validation_0\": row 1 has 1 labels, row 0 has 2")
             (xgb-regressor-fit X targets #:eval-set (list (cons (take X 2) '((1 2) (3)))))))

  (define small '((1.0 0.5) (2.0 1.5) (3.0 0.0) (4.0 2.0)))

  (test-case "targets that do not fit the rows are refused"
    (define-syntax-parse-rule (check-targets y (pattern ...))
      (begin
        (refused contract xgb-regressor-fit ("the y argument of" pattern ...)
                 (xgb-regressor-fit small y))
        (refused contract xgb-classifier-fit ("the y argument of" pattern ...)
                 (xgb-classifier-fit small y))))
    (check-targets '((1 2) (3 4) (5) (7 8)) ("row 2 has 1 labels, row 0 has 2"))
    (check-targets '((1 2) (3 4)) ("2 rows of labels for 4 rows"))
    (check-targets '(() () () ()) ("row 0 has no labels"))
    (check-targets (range 8) ("8 values for 4 rows"))
    (refused read xgb-regressor-fit ("y has a missing value" "row: 1" "label: 0")
             (xgb-regressor-fit small `((1 2) (,+nan.0 4) (5 6) (7 8)))))

  (test-case "several labels have two classes, whatever the column"
    (define-syntax-parse-rule (check-classes y sentence)
      (begin
        (refused contract xgb-classifier-fit ("the y argument of" sentence)
                 (xgb-classifier-fit small y))
        (refused contract xgb-rf-classifier-fit ("the y argument of" sentence)
                 (xgb-rf-classifier-fit small y))))
    (check-classes '((0 0) (0 0) (0 0) (0 0))
                   "every label is 0; a classifier needs at least two classes")
    (check-classes '((0 1) (1 2) (0 0) (1 1))
                   (string-append "y has 3 classes, (0 1 2); "
                                  "with several labels for each row there must be two"))
    (check-classes '((a b) (c d) (a a) (b b)) "y has 4 classes, (a b c d); with several labels")
    (define many (for/list ([i (in-range 400)]) (list i (- i))))
    (refused contract xgb-classifier-fit
             (#rx"y has 799 classes, [(]-399 [-0-9 ]+ [.][.][.][)]; with several labels")
             (xgb-classifier-fit (map list (range 400)) many)))

  (test-case "a label of one of several is refused with its place"
    (define-syntax-parse-rule (check-label y sentence)
      (refused contract xgb-classifier-fit ("the y argument of" sentence)
               (xgb-classifier-fit small y)))
    (check-label '((0 1) (1 0.5) (0 1) (1 0))
                 "label 1 of row 1 is 0.5; a label is an exact integer, a string or a symbol")
    (check-label `((0 1) (1 0) (,dataset-missing 1) (1 0)) "label 0 of row 2 is missing")
    (check-label '((0 1) (1 0) (0 1) (1 "a"))
                 "label 0 of row 0 is an integer and label 1 of row 3 is a string")
    (check-label (dataset-table '("u" "v") `((0 1 0 1) (0 1 ,dataset-missing 1)))
                 "label \"v\" of row 2 is missing")
    (define y '((0 1) (1 0) (0 1) (1 0)))
    (refused read xgb-classifier-fit
             ("#:eval-set has a label that the training data does not have"
              "evaluation set: \"validation_0\"" "row: 3" "column: 1" "label: 2" "classes: '(0 1)")
             (xgb-classifier-fit small y #:eval-set (list (cons small '((0 1) (1 0) (0 1) (1 2)))))))

  (test-case "a ranker has one target for each row"
    (define sentence "expected a sequence with one entry per row")
    (define-syntax-parse-rule (check-ranker data y pattern ...)
      (refused contract xgb-ranker-fit ("the y argument of" pattern ...)
               (xgb-ranker-fit data y #:group '(2 2))))
    (check-ranker small '((0 1) (1 0) (0 1) (1 0)) sentence)
    (check-ranker small (dataset-table '("u" "v") '((0 1 0 1) (1 0 1 0))) sentence)
    (define table (dataset-table '("a" "u" "v") '((1 2 3 4) (0 1 0 1) (1 0 1 0))))
    (check-ranker table '("u" "v") "2 values for 4 rows")
    (define two-rows (dataset-table '("a" "u" "v") '((1 2) (0 1) (1 0))))
    (define one-column "expected a number for each row, or the name of one column")
    (refused contract xgb-ranker-fit ("the y argument of" one-column)
             (xgb-ranker-fit two-rows '("u" "v") #:group '(2)))
    (refused contract xgb-ranker-fit ("the #:eval-set argument of" one-column)
             (xgb-ranker-fit table "u" #:group '(2 2) #:eval-group '((2))
                             #:eval-set (list (cons two-rows '("u" "v")))))
    (refused contract xgb-ranker-fit ("the #:eval-set argument of" sentence)
             (xgb-ranker-fit small '(0 1 0 1) #:group '(2 2) #:eval-group '((2 2))
                             #:eval-set (list (cons small '((0 1) (1 0) (0 1) (1 0)))))))

  (test-case "a row has one weight"
    (define sentence "expected a sequence with one entry per row")
    (define weights '((1 2) (3 4) (5 6) (7 8)))
    (define y '((0 1) (1 0) (0 1) (1 0)))
    (refused contract xgb-regressor-fit ("the #:sample-weight argument of" sentence)
             (xgb-regressor-fit small y #:sample-weight weights))
    (refused contract xgb-classifier-fit ("the #:sample-weight argument of" sentence)
             (xgb-classifier-fit small y #:sample-weight weights))
    (refused contract xgb-regressor-fit ("the #:sample-weight argument of" "8 values for 4 rows")
             (xgb-regressor-fit small y #:sample-weight (append* weights)))
    (refused contract xgb-regressor-fit ("the #:sample-weight-eval-set argument of" sentence)
             (xgb-regressor-fit small y #:eval-set (list (cons small y))
                                #:sample-weight-eval-set (list weights)))
    (refused contract train ("the #:weights argument of" sentence)
             (train small #:labels y #:weights weights)))

  (test-case "an objective for one label is an error of the fit"
    (for ([(objective problem)
           (in-dict '(("reg:quantileerror" . "Multi-target is not yet supported by the quantile loss")
                      ("survival:cox" . "multioutput is not supported")
                      ("survival:aft" . "multioutput is not supported")))]
          [params (in-list '(((quantile_alpha . 0.5)) () ()))])
      (check-exn (pregexp (string-append "^xgb-regressor-fit: .*" problem))
                 (lambda () (xgb-regressor-fit X targets #:objective objective #:params params)))))

  (test-case "a loaded classifier has its classes and gives the same labels"
    (define result
      (xgb-classifier-fit X (words targets)
                          #:n-estimators 40
                          #:learning-rate 1
                          #:eval-set (list (cons X-test (map reverse (words targets-test))))
                          #:early-stopping-rounds 2
                          #:verbose-eval #f))
    (for ([copy (in-list (copies (booster-of result)))])
      (define loaded (booster->xgb-classifier-result copy))
      (check-equal? (xgb-classifier-result-classes loaded) '("no" "yes"))
      (check-equal? (xgb-classifier-predict loaded X-test) (xgb-classifier-predict result X-test))
      (check-equal? (xgb-classifier-predict-proba loaded X-test)
                    (xgb-classifier-predict-proba result X-test))
      (booster-delete-attr! copy "xgboost-rkt:estimator")
      (define plain (booster->xgb-classifier-result copy))
      (check-equal? (xgb-classifier-result-classes plain) '(0 1))
      (check-equal? (xgb-classifier-predict-proba plain X-test)
                    (xgb-classifier-predict-proba result X-test))))

  (test-case "a loaded regressor of trees with several outputs gives the same"
    (define result (fit-stopping #:multi-strategy "multi_output_tree"))
    (for ([copy (in-list (copies (booster-of result)))])
      (check-equal? (xgb-regressor-predict (booster->xgb-regressor-result copy) X-test)
                    (xgb-regressor-predict result X-test))))

  (test-case "a model of `train` with two classes is not one of two labels"
    (define ys (map last (codes targets)))
    (define b
      (train X #:labels ys #:rounds 3 #:params '((objective . "multi:softprob") (num_class . 2))))
    (define result (booster->xgb-classifier-result b))
    (define predicted (xgb-classifier-predict result X-test))
    (check-equal? predicted
                  (for/list ([row (in-list (predict b X-test))])
                    (match-define (list zero one) row)
                    (if (> one zero) 1 0))))

  (test-case "training goes on from a model of several labels"
    (define marked (mark X -999))
    (define result
      (xgb-classifier-fit marked (words targets) #:missing -999 #:params quiet))
    (define continued
      (train marked #:labels (codes targets) #:missing -999 #:rounds 4 #:from (booster-of result)))
    (define again (booster->xgb-classifier-result continued))
    (check-equal? (xgb-classifier-result-classes again) '("no" "yes"))
    (check-equal? (xgb-classifier-predict-proba again (mark X-test -999)) (predict continued X-test)))

  (test-case "columns of text are categories"
    (define table (columns->table toy))
    (define y (for/list ([label (in-list toy-labels)]) (list label (- label))))
    (define params '((max_depth . 2) (min_child_weight . 0)))
    (for ([strategy (in-list '("one_output_per_tree" "multi_output_tree"))])
      (define result
        (xgb-regressor-fit table y #:categorical #t #:params params #:n-estimators 6
                           #:multi-strategy strategy))
      (define b
        (train table #:labels y #:categorical #t #:rounds 6
               #:params (cons (cons 'multi_strategy strategy) params)))
      (check-equal? (xgb-regressor-predict result table) (predict b table))))

  (test-case "importances have a number for each feature, or a list for gblinear"
    (for ([strategy (in-list '("one_output_per_tree" "multi_output_tree"))])
      (define importances
        (xgb-regressor-result-feature-importances (regressor targets #:multi-strategy strategy)))
      (check-equal? (length importances) 3)
      (check-= (apply + importances) 1.0 1e-6))
    (define linear '((booster . gblinear) (nthread . 1) (updater . coord_descent) (verbosity . 0)))
    (define importances
      (xgb-regressor-result-feature-importances (regressor targets #:params linear)))
    (check-equal? (map length importances) '(2 2 2))
    (check-= (apply + (append* importances)) 1.0 1e-6))

  (test-case "a forest is n-estimators trees for each target, or for all"
    (define (trees strategy)
      (~> (xgb-rf-regressor-fit X targets #:n-estimators 7 #:multi-strategy strategy)
          booster-of
          booster-dump
          length))
    (check-equal? (map trees '(#f one_output_per_tree multi_output_tree)) '(14 14 7))
    (define forest (xgb-rf-classifier-fit X (words targets) #:params quiet))
    (check-shape (xgb-classifier-predict-proba forest X-test) 2)))
