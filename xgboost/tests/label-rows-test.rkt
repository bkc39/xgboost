#lang racket/base

;; Several labels for each row, in every form that holds them.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           ffi/vector
           (only-in polars dataframe series)
           (only-in racket/dict in-dict)
           (only-in racket/flonum flvector)
           (only-in racket/format ~a)
           (only-in racket/list append* range)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../core/input-contracts.rkt" data-source label-rows-problem)
           "../main.rkt"
           "fixtures.rkt"
           "input-kinds.rkt"
           "refusal.rkt")

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
  (define two '((0.5 5.0) (1.5 -6.0) (2.5 7.0) (3.5 -8.0)))
  (define three (map (lambda (row) (cons 9.0 row)) two))
  (define one '((0.5) (1.5) (2.5) (3.5)))

  (define (label-forms labels)
    (append (for/list ([k (in-list data-kinds)]
                       #:unless (kind-flat? k))
              (cons (kind-name k) ((kind-convert k) labels)))
            (list (cons 'f32vector-rows (map list->f32vector labels)))))

  (define (beside labels)
    (map append rows labels))

  (define (named-tables labels)
    (define names
      (append '("a" "b") (map (lambda (i) (format "y~a" i)) (range (length (car labels))))))
    (for/list ([convert (in-list (list rows->table rows->dataframe))])
      (convert (beside labels) names)))

  (define-values (indptr indices entries) (rows->csr rows))
  (define-values (column-indptr row-indices column-entries) (rows->csc rows))

  (test-case "the labels of a matrix are the rows that it was given"
    (for* ([labels (in-list (list two three))]
           [(form given) (in-dict (label-forms labels))])
      (with-check-info (['form form])
        (check-equal? (~> rows (dmatrix #:labels given) dmatrix-label) labels)))
    (check-equal? (dmatrix-label (dmatrix rows #:labels '#(#(1 2) (3 4) #(1/2 6) (7 8))))
                  '((1.0 2.0) (3.0 4.0) (0.5 6.0) (7.0 8.0)))
    (check-equal? (dmatrix-label (dmatrix '((1 2)) #:labels '((1 2)))) '((1.0 2.0)))
    (define rain (dataframe (list (series '(#t #f #t #f) #:name "rain")
                                  (series '(1 0 0 1) #:name "wind"))))
    (check-equal? (dmatrix-label (dmatrix rows #:labels rain))
                  '((1.0 1.0) (0.0 0.0) (1.0 0.0) (0.0 1.0))))

  (test-case "columns named as labels are the labels, in the order of the names, and no features"
    (for ([X (in-list (named-tables three))])
      (define dm (dmatrix X #:labels '("y0" y1 "y2")))
      (check-equal? (dmatrix-label dm) three)
      (check-equal? (dmatrix-feature-names dm) '("a" "b"))
      (check-equal? (dmatrix->list dm) rows)
      (define reversed (dmatrix X #:labels '("y2" "y1") #:weights "y0"))
      (check-equal? (dmatrix-label reversed) (map reverse two))
      (check-equal? (dmatrix-feature-names reversed) '("a" "b"))
      (define model
        (train X #:labels '("y1" "y2") #:columns '("b") #:rounds 1 #:verbosity 0
               #:evals (list (cons "same" X)) #:verbose-eval #f))
      (check-equal? (booster-feature-names model) '("b"))
      (define other (dmatrix X #:labels '("y1" "y2") #:columns '("b")))
      (check-equal? (predict model X #:columns '("b")) (predict model other))))

  (test-case "an evaluation table, and a table to go on with, have no feature of a label's column"
    (define labels '("y0" "y1" "y2"))
    (define (train-on X #:from [from #f])
      (train X #:labels labels #:rounds 1 #:from from #:evals (list (cons "same" X))
             #:verbosity 0 #:verbose-eval #f))
    (for ([X (in-list (named-tables three))])
      (define model (train-on X))
      (check-equal? (booster-feature-names model) '("a" "b"))
      (check-equal? (booster-boosted-rounds (train-on X #:from model)) 2)))

  (test-case "one column of labels is a label for each row"
    (define flat (append* one))
    (define (model-bytes X labels)
      (define dm (dmatrix X #:labels labels))
      (check-equal? (dmatrix-label dm) flat)
      (booster->model-bytes
       (train dm #:rounds 3 #:params '((min_child_weight . 0)) #:verbosity 0)))
    (define expected (model-bytes rows flat))
    (for ([(form given) (in-dict (label-forms one))])
      (with-check-info (['form form])
        (check-equal? (model-bytes rows given) expected)))
    (for ([X (in-list (named-tables one))])
      (define of-names (model-bytes X "y0"))
      (for ([names (in-list '(y0 ("y0") (y0)))])
        (check-equal? (model-bytes X names) of-names))))

  (test-case "a slice has the labels of its rows"
    (for* ([labels (in-list (list two three))]
           [is (in-list '((0 1 2 3) (3 0) (2) (1 1 3 1)))])
      (check-equal? (dmatrix-label (dmatrix-slice (dmatrix rows #:labels labels) is))
                    (map (lambda (i) (list-ref labels i)) is))))

  (test-case "a saved matrix keeps its labels"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "two.dmatrix"))
       (dmatrix-save-binary! (dmatrix rows #:labels two) file)
       (check-equal? (dmatrix-label (uri->dmatrix file)) two))))

  (test-case "new labels may be more or fewer for each row"
    (define dm (dmatrix rows #:labels (append* one)))
    (for ([labels (in-list (list two (append* one) three (append* one)))])
      (dmatrix-set-label! dm labels)
      (check-equal? (dmatrix-label dm) labels)))

  (test-case "a base margin is read as it was given, in rows"
    (check-equal? (dmatrix-base-margin (dmatrix rows #:base-margin two)) two)
    (check-equal? (dmatrix-base-margin (dmatrix rows #:base-margin (append* two))) two)
    (check-equal? (dmatrix-base-margin (dmatrix rows #:base-margin one)) (append* one))
    (check-equal? (dmatrix-base-margin (dmatrix rows)) '()))

  (test-case "every constructor takes rows of labels"
    (for ([dm (in-list (list (csr->dmatrix indptr indices entries 2 #:labels two)
                             (csc->dmatrix column-indptr row-indices column-entries 4 #:labels two)
                             (columns->dmatrix (rows->columns rows) #:labels two)
                             (dmatrix (list->f32vector (append* rows)) #:ncol 2 #:labels two)))])
      (check-equal? (dmatrix-label dm) two)))

  (test-case "a matrix without rows takes no labels"
    (define none (dataset-table '("a" "y" "z") '(() () ())))
    (define labels (dataset-table '("y" "z") '(() ())))
    (for ([dm (in-list (list (dmatrix none #:labels '("y" "z")) (dmatrix none #:labels labels)))])
      (check-equal? (dmatrix-label dm) '())))

  (define (check-every kind patterns labels #:X [X rows])
    (define (check who thunk #:argument [argument "#:labels"])
      (define named
        (if (eq? kind 'contract) (format "the ~a argument of" argument) argument))
      (check-refused kind who (cons named patterns) thunk))
    (check 'dmatrix (lambda () (dmatrix X #:labels labels)))
    (check 'train (lambda () (train X #:labels labels #:rounds 1)))
    (check 'cv (lambda () (cv X #:labels labels #:rounds 1)))
    (when (eq? X rows)
      (check 'csr->dmatrix (lambda () (csr->dmatrix indptr indices entries 2 #:labels labels)))
      (check 'csc->dmatrix
             (lambda ()
               (csc->dmatrix column-indptr row-indices column-entries 4 #:labels labels)))
      (check 'columns->dmatrix
             (lambda () (columns->dmatrix (rows->columns rows) #:labels labels)))
      (check 'dmatrix-set-label! #:argument "xs"
             (lambda () (dmatrix-set-label! (dmatrix rows) labels)))))

  (test-case "labels that do not fit the rows are refused"
    (check-every 'contract '("row 2 has 1 labels, row 0 has 2") '((1 2) (3 4) (5) (7 8)))
    (check-every 'contract '("3 rows of labels for 4 rows") '((1 2) (3 4) (5 6)))
    (check-every 'contract '("row 0 has no labels") '(() () () ()))
    (check-every 'contract '("row 1 is not a list, vector, f32vector or flvector")
                 '((1 2) 3 (4 5) (6 7)))
    (check-every 'contract '("8 values for 4 rows") (range 8))
    (check-every 'contract '("8 values for 4 rows") (list->f32vector (append* two)))
    (for ([convert (in-list (list rows->table rows->dataframe))])
      (check-every 'contract '("3 rows of labels for 4 rows") (convert (cdr two))))
    (check-every 'contract '("0 rows of labels for 4 rows") (dataframe '())))

  (test-case "names of columns that X does not have are refused"
    (for ([X (in-list (named-tables two))])
      (check-every #:X X 'contract '("X has no column named \"z\"") '("y0" "z"))
      (check-every #:X X 'contract '("column \"y0\" is there twice") '("y0" y0))
      (check-every #:X X 'contract '("0 values for 4 rows") '())))

  (test-case "a label that is not a finite number is refused with its place"
    (define problems
      (hash +nan.0 "has a missing value"
            dataset-missing "has a missing value"
            +inf.0 "has an element that is infinite as a 32-bit float"
            1e39 "has an element that is infinite as a 32-bit float"
            "a" "has an element that is not a real number"
            #t "has an element that is not a real number"))
    (for ([(cell problem) (in-hash problems)])
      (define labels `((1 2) (3 4) (5 ,cell) (7 8)))
      (check-every 'read (list problem "row: 2" "label: 1" (format "element: ~s" cell)) labels)
      (define columns (list '(1 3 5 7) (list 2 4 cell 8)))
      (unless (or (boolean? cell) (string? cell))
        (check-every 'read (list problem "row: 2" "label: \"z\"") (dataset-table '("y" "z") columns))
        (check-every #:X (dataset-table '("a" "y" "z") (cons '(1 2 3 4) columns)) 'read
                     (list problem "row: 2" "label: \"z\"")
                     '("y" "z"))))
    (refused read dmatrix ("#:labels has an element that is not a real number"
                           "row: 0" "label: \"z\"" "element: \"a\"")
             (dmatrix rows #:labels (dataset-table '("y" "z") '((1 2 3 4) ("a" "b" "c" "d")))))
    (define words
      (dataframe (list (series '(1 2 3 4) #:name "y") (series '("a" "b" "c" "d") #:name "z"))))
    (check-every 'read '("has a column that is not numeric" "column: \"z\"") words))

  (test-case "only labels may be a list of columns"
    (define X (dataset-table '("a" "b" "y") '((1 2) (4 1) (0 1))))
    (define names '("a" "b"))
    (define text "has an element that is not a real number")
    (define (complaint keyword problem)
      (list (~a keyword " " problem) "row: 0" "element: \"a\""))
    (check-refused 'read 'dmatrix (complaint "#:weights" text)
                   (lambda () (dmatrix X #:weights names)))
    (check-refused 'read 'dmatrix (complaint "#:base-margin" text)
                   (lambda () (dmatrix X #:base-margin names)))
    (check-refused 'read 'dmatrix (complaint "#:qid" "has an element that is not an integer")
                   (lambda () (dmatrix X #:qid names)))
    (check-refused 'read 'dmatrix (complaint "#:label-lower-bound" text)
                   (lambda () (dmatrix X #:label-lower-bound names)))
    (check-refused 'read 'dmatrix (complaint "#:label-upper-bound" text)
                   (lambda () (dmatrix X #:label-upper-bound names)))
    (check-refused 'read 'train (complaint "#:weights" text)
                   (lambda () (train X #:labels "y" #:weights names)))
    (check-refused 'read 'xgb-regressor-fit (complaint "#:sample-weight" text)
                   (lambda () (xgb-regressor-fit X "y" #:sample-weight names)))
    (refused contract train ("evaluation set \"same\" needs #:weights to name a column")
             (train X #:labels "y" #:weights names #:evals (list (cons "same" X)))))

  (test-case "the values of a matrix are replaced, not taken away"
    (define dm (dmatrix rows #:labels two))
    (define ranked (dmatrix rows #:group '(3 1)))
    (define-values (per-row per-group sizes)
      (values "expected a sequence with one entry per row"
              "expected a sequence with one weight per group"
              "expected a sequence of group sizes"))
    (refused contract dmatrix-set-label! (per-row) (dmatrix-set-label! dm #f))
    (refused contract dmatrix-set-weight! (per-row) (dmatrix-set-weight! dm #f))
    (refused contract dmatrix-set-weight! (per-group) (dmatrix-set-weight! ranked #f))
    (refused contract dmatrix-set-base-margin! (per-row) (dmatrix-set-base-margin! dm #f))
    (refused contract dmatrix-set-label-lower-bound! (per-row)
             (dmatrix-set-label-lower-bound! dm #f))
    (refused contract dmatrix-set-label-upper-bound! (per-row)
             (dmatrix-set-label-upper-bound! dm #f))
    (refused contract dmatrix-set-group! (sizes) (dmatrix-set-group! dm #f)))

  (test-case "a column of labels is no feature"
    (for ([X (in-list (named-tables two))])
      (define taken "#:columns has \"y1\", the column of #:labels")
      (refused contract dmatrix (taken) (dmatrix X #:labels '("y0" "y1") #:columns '("a" "y1")))
      (refused contract train (taken) (train X #:labels '("y0" "y1") #:columns '("a" "y1")))
      (refused contract cv (taken) (cv X #:labels '("y0" "y1") #:columns '("a" "y1")))
      (define categorical "#:categorical has \"y1\", the column of #:labels")
      (refused contract dmatrix (categorical)
               (dmatrix X #:labels '("y0" "y1") #:categorical '("y1")))
      (refused contract train (categorical)
               (train X #:labels '("y0" "y1") #:categorical '("y1")))
      (refused contract cv (categorical) (cv X #:labels '("y0" "y1") #:categorical '("y1")))
      (define every '("a" "b" "y0" "y1"))
      (refused contract dmatrix ("X has no feature columns") (dmatrix X #:labels every))
      (refused contract train ("X has no feature columns") (train X #:labels every))
      (refused contract cv ("X has no feature columns") (cv X #:labels every))
      (refused contract dmatrix ("#:feature-names: 4 values for 2 feature columns")
               (dmatrix X #:labels '("y0" "y1") #:feature-names '("a" "b" "c" "d")))))

  ;; The labels of a classifier may be text, as a list of the names of columns is.
  (test-case "a list of text with one for each row is labels where labels may be text"
    (match-define (list table _) (named-tables two))
    (define src (data-source table))
    (define (problem labels)
      (label-rows-problem src labels #:text? #t))
    (check-false (problem '("yes" "no" "yes" "no")))
    (check-false (problem '(a b a b)))
    (check-false (problem '("y0" "y1")))
    (check-equal? (problem '("y0" "z")) "X has no column named \"z\"")
    (check-equal? (label-rows-problem src '("yes" "no" "yes" "no"))
                  "column \"yes\" is there twice")
    (check-equal? (label-rows-problem src #f #:optional? #f)
                  "expected a sequence with one entry per row, or a column name"))

  (test-case "text labels of a classifier are not columns, whatever they say"
    (define X (dataset-table '("a" "b" "c") '((1 2 3 4) (4 1 3 2) (0 1 0 1))))
    (define labels '("a" "b" "a" "b"))
    (define fit
      (xgb-classifier-fit X labels #:columns '("a" "b") #:categorical '() #:min-child-weight 0
                          #:n-estimators 2 #:verbose-eval #f))
    (check-equal? (xgb-classifier-result-n-features-in fit) 2)
    (define of-all (xgb-classifier-fit X labels #:n-estimators 2 #:verbose-eval #f))
    (check-equal? (booster-feature-names (xgb-classifier-result-booster of-all)) '("a" "b" "c"))
    (define set (cons X labels))
    (check-equal? (xgb-classifier-result-n-features-in
                   (xgb-classifier-fit X labels #:eval-set (list set) #:n-estimators 2
                                       #:verbose-eval #f))
                  3)))
