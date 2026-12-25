#lang racket/base

;; Each kind of wrong input is refused by the function the caller used, in
;; the caller's words, either by its contract or while the values are read.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           ffi/vector
           (only-in polars dataframe polars-null series)
           (only-in racket/contract/combinator exn:fail:contract:blame?)
           (only-in racket/flonum flvector)
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           (only-in racket/string string-prefix?)
           rackunit
           syntax/parse/define
           "../main.rkt"
           "input-kinds.rkt")

  ;; Checks that `thunk` is refused by `who`, with every one of `patterns` in the
  ;; message, by a contract that blames the caller (kind 'contract) or not
  ;; (kind 'read).
  (define (check-refused kind who patterns thunk)
    (define (refused? e)
      (and (exn:fail:contract? e)
           (eq? (exn:fail:contract:blame? e) (eq? kind 'contract))))
    (define e (with-handlers ([exn:fail? values]) (thunk)))
    (with-check-info (['function who] ['patterns patterns] ['raised e])
      (check-pred refused? e)
      (when (exn? e)
        (define message (exn-message e))
        (check-true (string-prefix? message (format "~a:" who)))
        (check-false (regexp-match? #rx"XGDMatrix|XGBooster" message))
        (for ([pattern (in-list patterns)])
          (check-regexp-match (if (string? pattern) (regexp-quote pattern) pattern) message)))))

  (define-syntax-parse-rule (refused kind who (pattern ...) expr)
    (check-refused 'kind 'who (list pattern ...) (lambda () expr)))

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
  (define ys '(1.0 2.0 3.0 4.0))
  (define flat (f32vector 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0))
  (define wide '((1 2 3) (4 5 6)))
  (define cells '((1.0 2.0 1.0) (3.0 4.0 2.0) (5.0 6.0 3.0) (7.0 8.0 4.0)))
  (define cell-names '("a" "b" "y"))
  (define named-cells (list (rows->table cells cell-names) (rows->dataframe cells cell-names)))
  (match-define (list table frame) named-cells)
  (define dm (dmatrix rows #:labels ys))
  (define model (train dm #:rounds 1 #:verbosity 0))
  (define named-model (train table #:labels "y" #:rounds 1 #:verbosity 0))

  (define-values (indptr indices entries) (rows->csr rows))
  (define columns (rows->columns rows))

  ;; Each function that reads any matrix, given one, and the name it reports.
  (define (check-every-reader kind patterns X #:ncol [ncol #f] #:missing [missing +nan.0])
    (check-refused kind 'dmatrix patterns (lambda () (dmatrix X #:ncol ncol #:missing missing)))
    (check-refused kind 'train patterns
                   (lambda () (train X #:labels ys #:ncol ncol #:missing missing)))
    (check-refused kind 'predict patterns
                   (lambda () (predict model X #:ncol ncol #:missing missing)))
    (check-refused kind 'inplace-predict patterns
                   (lambda () (inplace-predict model X #:ncol ncol #:missing missing))))

  (test-case "the shape of X"
    (define in-X #rx"the X argument of|1st argument of|2nd argument of")
    (check-every-reader 'contract (list in-X "expected at least one row") '())
    (check-every-reader 'contract (list in-X "expected at least one row") (vector))
    (check-every-reader 'contract (list in-X "expected at least one column") '(() ()))
    (check-every-reader 'contract (list in-X "row 1 has 1 cells, row 0 has 2") '((1 2) (3)))
    (check-every-reader 'contract (list in-X "row 1 is not a list, vector") '((1 2) 3))
    (define not-data "expected rows, a table, a DataFrame, or a flat f32vector or flvector")
    (for ([X (in-list (list '(1 2 3) 5 "a.csv" (f64vector 1.0) (vector 1 2)))])
      (check-every-reader 'contract (list in-X not-data) X))
    (check-every-reader 'contract '("X is an flvector, which needs #:ncol") (flvector 1.0 2.0))
    (check-every-reader 'contract '("X is an f32vector, which needs #:ncol") (f32vector 1.0 2.0))
    (refused contract dmatrix ("expected at least one column") (dmatrix (dataframe '()))))

  (test-case "#:ncol"
    (define five (flvector 1.0 2.0 3.0 4.0 5.0))
    (check-every-reader 'contract '("#:ncol" "5 values do not make rows of 2") five #:ncol 2)
    (check-every-reader 'contract '("#:ncol" "expected a positive integer") five #:ncol 0)
    (for ([X (in-list (list rows table frame))])
      (check-every-reader 'contract
                          '("the #:ncol argument of" "X is not a flat vector")
                          X
                          #:ncol 2)))

  (test-case "#:missing"
    (for ([missing (in-list '(a "0" 1+2i))])
      (define patterns '("the #:missing argument of" "expected a real number"))
      (for ([X (in-list (list rows table frame))])
        (check-every-reader 'contract patterns X #:missing missing))
      (define-syntax-parse-rule (check who argument ...)
        (check-refused 'contract 'who patterns (lambda () (who argument ... #:missing missing))))
      (check csr->dmatrix indptr indices entries 2)
      (check csc->dmatrix indptr indices entries 2)
      (check columns->dmatrix columns)
      (check inplace-predict-csr model indptr indices entries 2)
      (check inplace-predict-columns model columns)))

  (test-case "#:columns"
    (define in-columns "the #:columns argument of")
    (refused contract dmatrix (in-columns "X has no column names") (dmatrix rows #:columns '("a")))
    (refused contract dmatrix (in-columns "X has no column names")
             (dmatrix flat #:ncol 2 #:columns '("a")))
    (for ([X (in-list named-cells)])
      (refused contract dmatrix (in-columns "X has no column named \"z\"")
               (dmatrix X #:columns '("a" "z")))
      (refused contract dmatrix (in-columns "column \"a\" is there twice")
               (dmatrix X #:columns '("a" a)))
      (refused contract dmatrix (in-columns "expected a non-empty list of column names")
               (dmatrix X #:columns '()))
      (refused contract dmatrix ("#:columns has \"y\", the column of #:labels")
               (dmatrix X #:labels "y" #:columns '("a" y)))
      (refused contract train ("#:columns has \"y\", the column of #:labels")
               (train X #:labels "y" #:columns '("a" "y")))
      (refused contract predict (in-columns "X has no column named \"z\"")
               (predict named-model X #:columns '("a" "z")))
      (refused contract inplace-predict (in-columns "X has no column named \"z\"")
               (inplace-predict named-model X #:columns '("a" "z")))
      (refused contract dmatrix ("X has no feature columns")
               (dmatrix X #:labels "y" #:weights "a" #:base-margin "b"))))

  (test-case "values per row have one entry per row"
    (define three '(1 2 3))
    (define-syntax-parse-rule (short keyword)
      (let ([patterns (list (format "the ~a argument of" 'keyword) "3 values for 4 rows")])
        (check-refused 'contract 'dmatrix patterns (lambda () (dmatrix rows keyword three)))
        (check-refused 'contract 'dmatrix patterns (lambda () (dmatrix frame keyword three)))
        (check-refused 'contract 'dmatrix patterns
                       (lambda () (dmatrix flat #:ncol 2 keyword three)))
        (check-refused 'contract 'csr->dmatrix patterns
                       (lambda () (csr->dmatrix indptr indices entries 2 keyword three)))
        (check-refused 'contract 'csc->dmatrix patterns
                       (lambda () (csc->dmatrix (u64vector 0 1) (u32vector 0) (f32vector 1.0) 4
                                                keyword three)))
        (check-refused 'contract 'columns->dmatrix patterns
                       (lambda () (columns->dmatrix columns keyword three)))))
    (short #:labels)
    (short #:weights)
    (short #:qid)
    (short #:base-margin)
    (short #:label-lower-bound)
    (short #:label-upper-bound)
    (refused contract train ("the #:labels argument of" "3 values for 4 rows")
             (train rows #:labels three))
    (refused contract train ("the #:weights argument of" "3 values for 4 rows")
             (train rows #:labels ys #:weights three))
    (refused contract dmatrix
             ("the #:labels argument of" "expected a sequence with one entry per row")
             (dmatrix rows #:labels 5))
    (refused contract dmatrix ("the #:base-margin argument of" "6 values for 4 rows")
             (dmatrix rows #:base-margin '(1 2 3 4 5 6))))

  (test-case "groups"
    (define in-group "the #:group argument of")
    (refused contract dmatrix (in-group "the group sizes sum to 5, but there are 4 rows")
             (dmatrix rows #:group '(2 3)))
    (refused contract dmatrix (in-group "non-negative integers") (dmatrix rows #:group '(5 -1)))
    (refused contract dmatrix (in-group "non-negative integers") (dmatrix rows #:group '(2.0 2.0)))
    (refused contract dmatrix (in-group "non-negative integers") (dmatrix table #:group "y"))
    (refused contract csr->dmatrix (in-group "the group sizes sum to 5, but there are 4 rows")
             (csr->dmatrix indptr indices entries 2 #:group '(2 3)))
    (refused contract dmatrix ("#:group and #:qid describe the same thing; give one")
             (dmatrix rows #:group '(2 2) #:qid '(1 1 2 2)))
    (refused contract columns->dmatrix ("#:group and #:qid describe the same thing; give one")
             (columns->dmatrix columns #:group '(2 2) #:qid '(1 1 2 2)))
    (define in-weights "the #:weights argument of")
    (refused contract dmatrix (in-weights "4 values for 2 groups")
             (dmatrix rows #:group '(2 2) #:weights ys))
    (refused contract dmatrix (in-weights "4 values for 2 groups")
             (dmatrix rows #:qid '(1 1 2 2) #:weights ys))
    (refused contract dmatrix (in-weights "one per group")
             (dmatrix table #:qid '(1 1 2 2) #:weights "y")))

  (test-case "feature names, types and weights"
    (refused contract dmatrix ("#:feature-names: 2 values for 3 feature columns")
             (dmatrix wide #:feature-names '("a" "b")))
    (refused contract dmatrix ("#:feature-types: 2 values for 3 feature columns")
             (dmatrix wide #:feature-types '("int" "int")))
    (refused contract dmatrix ("#:feature-weights: 2 values for 3 feature columns")
             (dmatrix wide #:feature-weights '(1 1)))
    (refused contract dmatrix ("#:feature-names: 3 values for 2 feature columns")
             (dmatrix table #:labels "y" #:feature-names '("a" "b" "c")))
    (refused contract csc->dmatrix ("#:feature-names: 1 values for 2 feature columns")
             (csc->dmatrix (u64vector 0 1 1) (u32vector 0) (f32vector 1.0) 4
                           #:feature-names '("a")))
    (refused contract dmatrix ("the #:feature-weights argument of" "expected a list, vector")
             (dmatrix rows #:feature-weights 1))
    (refused contract dmatrix ("the #:feature-names argument of" "expected a list of strings")
             (dmatrix rows #:feature-names '(a b)))
    (refused contract dmatrix ("the #:feature-names argument of" "name \"a\" is there twice")
             (dmatrix rows #:feature-names '("a" "a")))
    (refused contract dmatrix ("the #:feature-names argument of" "\"a[0]\" has a [, ] or <")
             (dmatrix rows #:feature-names '("a[0]" "b")))
    (refused contract dmatrix ("the #:feature-types argument of" "\"str\" is not \"int\"")
             (dmatrix rows #:feature-types '("int" "str"))))

  (test-case "column names"
    (refused contract dmatrix ("the #:labels argument of" "\"y\" is a column name, but X has no")
             (dmatrix rows #:labels "y"))
    (refused contract train ("the #:labels argument of" "\"y\" is a column name, but X has no")
             (train flat #:ncol 2 #:labels "y"))
    (refused contract csr->dmatrix
             ("the #:labels argument of" "\"y\" is a column name, but X has no")
             (csr->dmatrix indptr indices entries 2 #:labels "y"))
    (for ([X (in-list named-cells)])
      (refused contract dmatrix ("the #:labels argument of" "X has no column named \"z\"")
               (dmatrix X #:labels "z"))
      (refused contract train ("the #:weights argument of" "X has no column named z")
               (train X #:labels "y" #:weights 'z))))

  (test-case "a DMatrix has its data already"
    (define already "X is a DMatrix, which has its data already")
    (define-syntax-parse-rule (check-train keyword value)
      (check-refused 'contract 'train (list (format "the ~a argument of" 'keyword) already)
                     (lambda () (train dm keyword value))))
    (check-train #:labels ys)
    (check-train #:weights ys)
    (check-train #:columns '("a"))
    (check-train #:ncol 2)
    (check-train #:missing 0)
    (define-syntax-parse-rule (check-predict keyword value)
      (check-refused 'contract 'predict (list (format "the ~a argument of" 'keyword) already)
                     (lambda () (predict model dm keyword value))))
    (check-predict #:columns '("a"))
    (check-predict #:ncol 2)
    (check-predict #:missing 0)
    (refused contract inplace-predict ("expected rows, a table") (inplace-predict model dm)))

  (test-case "training"
    (refused contract train ("#:labels is missing" "#:objective-fn") (train rows))
    (refused contract train ("#:labels is missing" "#:objective-fn") (train frame))
    (define in-evals "the #:evals argument of")
    (refused contract train (in-evals "\"valid\" has nowhere to carry labels; make it a DMatrix")
             (train rows #:labels ys #:evals (list (cons "valid" rows))))
    (refused contract train (in-evals "\"valid\" needs #:labels to name a column")
             (train frame #:labels ys #:evals (list (cons "valid" frame))))
    (refused contract train (in-evals "\"valid\" needs #:weights to name a column")
             (train frame #:labels "y" #:weights ys #:evals (list (cons "valid" frame))))
    (refused contract train (in-evals "\"valid\" can be a table or a DataFrame only when X is one")
             (train dm #:evals (list (cons "valid" frame))))
    (refused contract train (in-evals "\"valid\" has no column named \"y\"")
             (train frame #:labels "y"
                    #:evals (list (cons "valid" (rows->dataframe rows '("a" "b"))))))
    (for ([X (in-list named-cells)]
          [set (in-list (list (rows->table rows '("a" "y")) (rows->dataframe rows '("a" "y"))))])
      (refused contract train (in-evals "\"valid\" has no column named \"b\"")
               (train X #:labels "y" #:columns '("a" "b") #:evals (list (cons "valid" set)))))
    (refused contract train (in-evals "expected a list of pairs") (train dm #:evals (list dm)))
    (refused contract inplace-predict ("the #:output argument of" "'leaf")
             (inplace-predict model rows #:output 'leaf)))

  (test-case "evaluation, printing and early stopping"
    (define own (dmatrix rows #:labels ys))
    (define valid (list (cons "valid" own)))
    (for ([evals (in-list '(#f ()))])
      (check-refused 'contract 'train '("#:early-stopping-rounds needs" "#:evals")
                     (lambda ()
                       (if evals
                           (train own #:early-stopping-rounds 3 #:evals evals)
                           (train own #:early-stopping-rounds 3)))))
    (for ([rounds (in-list '(0 #t -1 1.0))])
      (refused contract train ("the #:early-stopping-rounds argument of")
               (train own #:evals valid #:early-stopping-rounds rounds)))
    (for ([period (in-list '(0 -1 yes))])
      (refused contract train ("the #:verbose-eval argument of")
               (train own #:evals valid #:verbose-eval period)))
    (refused contract train ("the #:maximize? argument of")
             (train own #:evals valid #:early-stopping-rounds 1 #:maximize? 'yes))
    (for ([metric (in-list '(5 () ("mae" 5)))])
      (refused contract train ("the #:eval-metric argument of") (train own #:eval-metric metric)))
    (define in-evals "the #:evals argument of")
    (refused contract train (in-evals "name \"valid\" is there twice")
             (train own #:evals (append valid valid)))
    (for ([name (in-list '("a\tb" "a\nb" "a\0b"))])
      (refused contract train (in-evals (format "name ~s has a tab, a newline or a NUL" name))
               (train own #:evals (list (cons name own)))))
    (refused read train ("#:early-stopping-rounds has no metric")
             (train own #:evals valid #:early-stopping-rounds 1
                    #:params '((disable_default_eval_metric . 1) (verbosity . 0)))))

  (test-case "'best needs a best round"
    (define problem "the model was not trained with early stopping")
    (define in-end "the #:iteration-end argument of")
    (refused contract predict (in-end problem) (predict model dm #:iteration-end 'best))
    (refused contract inplace-predict (in-end problem)
             (inplace-predict model rows #:iteration-end 'best))
    (refused contract inplace-predict-csr (in-end problem)
             (inplace-predict-csr model (u64vector 0 1) (u32vector 0) (f32vector 1.0) 2
                                  #:iteration-end 'best))
    (refused contract inplace-predict-columns (in-end problem)
             (inplace-predict-columns model (make-list 2 (f32vector 1.0)) #:iteration-end 'best))
    (refused contract predict (in-end "expected a number of rounds, or 'best")
             (predict model dm #:iteration-end 'last)))

  (test-case "#:params is a hash or pairs of a name and a value"
    (define in-params "the #:params argument of")
    (refused contract train (in-params "(eta 0.1) is a list; write (eta . 0.1)")
             (train dm #:params '((eta 0.1))))
    (refused contract train (in-params "is not a name paired with")
             (train dm #:params '((monotone_constraints . (1 0)))))
    (refused contract train (in-params "is not a name paired with") (train dm #:params '((1 . 2))))
    (refused contract train (in-params "is not a name paired with") (train dm #:params '(eta 0.1)))
    (refused contract train (in-params "(eta 0.1) is a list; write (eta . 0.1)")
             (train dm #:params (hash 'eta '(0.1))))
    (refused contract train (in-params "expected a hash or an association list")
             (train dm #:params "eta=0.1")))

  (test-case "buffers"
    (define uneven (list (f32vector 1.0 2.0) (f32vector 1.0)))
    (define problem "column 1 has 1 values, column 0 has 2")
    (refused contract columns->dmatrix (#rx"the columns argument of" problem)
             (columns->dmatrix uneven))
    (refused contract inplace-predict-columns (#rx"the columns argument of" problem)
             (inplace-predict-columns model uneven))
    (refused contract columns->dmatrix ("expected a non-empty list of f32vectors")
             (columns->dmatrix '()))
    (refused contract csr->dmatrix ("indptr is empty")
             (csr->dmatrix (u64vector) (u32vector) (f32vector) 1)))

  (test-case "the setters"
    (define three '(1 2 3))
    (define-syntax-parse-rule (short argument set! value pattern)
      (refused contract set! ((format "the ~a argument of" 'argument) pattern) (set! dm value)))
    (short xs dmatrix-set-label! three "3 values for 4 rows")
    (short xs dmatrix-set-weight! three "3 values for 4 rows")
    (short xs dmatrix-set-base-margin! three "3 values for 4 rows")
    (short xs dmatrix-set-label-lower-bound! three "3 values for 4 rows")
    (short xs dmatrix-set-label-upper-bound! three "3 values for 4 rows")
    (short sizes dmatrix-set-group! three "the group sizes sum to 6, but there are 4 rows")
    (short names dmatrix-set-feature-names! '("a") "1 values for 2 feature columns")
    (short types dmatrix-set-feature-types! '("int") "1 values for 2 feature columns")
    (define ranked (dmatrix rows #:group '(2 2)))
    (refused contract dmatrix-set-weight! ("the xs argument of" "4 values for 2 groups")
             (dmatrix-set-weight! ranked ys)))

  (define infinite-single "has an element that is infinite as a 32-bit float")
  (define huge (expt 10 400))

  (test-case "cells that are not numbers"
    (define problem "X has an element that is not a real number")
    (for ([cell (in-list (list #t 'a "1" 1+2i #f))])
      (check-every-reader 'read
                          (list problem "row: 1" "column: 0" (format "element: ~v" cell))
                          (list '(1 2) (list cell 3) '(1 2) '(1 2)))))

  (test-case "columns that are not numeric"
    (for ([X (in-list (list (dataset-table '("a" "s") '((1.0 2.0) ("u" "v")))
                            (dataframe (list (series '(1.0 2.0) #:name "a")
                                             (series '("u" "v") #:name "s")))))])
      (define patterns '("X has a column that is not numeric" "column: \"s\"" "type: 'string"))
      (check-refused 'read 'dmatrix patterns (lambda () (dmatrix X)))
      (check-refused 'read 'train patterns (lambda () (train X #:labels '(1 2))))
      (check-refused 'read 'predict patterns (lambda () (predict model X)))
      (check-refused 'read 'inplace-predict patterns (lambda () (inplace-predict model X)))))

  (test-case "values that are infinite as 32-bit floats"
    (define problem (string-append "X " infinite-single))
    (for ([cell (in-list (list 1e39 +inf.0 -inf.0 huge (- huge) 3.4028235677973366e38))])
      (check-every-reader 'read
                          (list problem "row: 2" "column: 1")
                          (list '(1 2) '(1 2) (list 1 cell) '(1 2))))
    (check-every-reader 'read (list problem "row: 1" "column: 0" "element: 1e")
                        (flvector 1.0 2.0 1e39 3.0 4.0 5.0 6.0 7.0) #:ncol 2)
    (check-every-reader 'read (list problem "row: 1" "column: 0" "element: +inf.0")
                        (f32vector 1.0 2.0 +inf.0 3.0 4.0 5.0 6.0 7.0) #:ncol 2)
    (for ([convert (in-list (list rows->table rows->dataframe))])
      (refused read dmatrix (problem "row: 1" "column: \"b\"" "element: 1e")
               (dmatrix (convert '((1.0 2.0) (3.0 1e39)) '("a" "b")))))
    (define bad (f32vector 1.0 -inf.0))
    (define two-rows (u64vector 0 1 2))
    (define zeros (u32vector 0 0))
    (define patterns (list (string-append "values " infinite-single) "index: 1" "element: -inf.0"))
    (check-refused 'read 'csr->dmatrix patterns (lambda () (csr->dmatrix two-rows zeros bad 2)))
    (check-refused 'read 'csc->dmatrix patterns (lambda () (csc->dmatrix two-rows zeros bad 2)))
    (check-refused 'read 'inplace-predict-csr patterns
                   (lambda () (inplace-predict-csr model two-rows zeros bad 2)))
    (define bad-columns (list (f32vector 1.0 2.0) bad))
    (define in-columns
      (list (string-append "columns " infinite-single) "row: 1" "column: 1" "element: -inf.0"))
    (check-refused 'read 'columns->dmatrix in-columns (lambda () (columns->dmatrix bad-columns)))
    (check-refused 'read 'inplace-predict-columns in-columns
                   (lambda () (inplace-predict-columns model bad-columns))))

  (test-case "labels, weights and other values per row"
    (define nulls
      (list (dataset-table '("a" "y") (list '(1.0 2.0) (list 1.0 dataset-missing)))
            (dataframe (list (series '(1.0 2.0) #:name "a")
                             (series (list 1.0 polars-null) #:name "y")))))
    (for ([X (in-list nulls)])
      (refused read dmatrix ("#:labels has a missing value" "row: 1") (dmatrix X #:labels "y"))
      (refused read train ("#:labels has a missing value" "row: 1") (train X #:labels "y")))
    (define-syntax-parse-rule (check keyword value problem)
      (check-refused 'read 'dmatrix
                     (list (format "~a ~a" 'keyword problem))
                     (lambda () (dmatrix rows keyword value))))
    (check #:labels '(1 +nan.0 2 3) "has a missing value")
    (check #:labels (f32vector 1.0 +nan.0 2.0 3.0) "has a missing value")
    (check #:labels '(1 +inf.0 2 3) infinite-single)
    (check #:labels (list 1 huge 2 3) infinite-single)
    (check #:labels '(1 #t 2 3) "has an element that is not a real number")
    (check #:weights '(1 -1 2 3) "has a negative element")
    (check #:weights '(1 +nan.0 2 3) "has a missing value")
    (check #:weights '(1 +inf.0 2 3) infinite-single)
    (check #:weights (f32vector 1.0 +inf.0 2.0 3.0) infinite-single)
    (check #:base-margin '(1 +nan.0 2 3) "has a missing value")
    (check #:label-lower-bound '(1 +nan.0 2 3) "has a missing value")
    (check #:label-upper-bound '(1 +nan.0 2 3) "has a missing value")
    (check #:qid '(1 2 1 2) "decreases")
    (check #:qid '(1 2.0 3 4) "has an element that is not an integer from 0 to 4294967295")
    (check #:qid (list 1 2 3 (expt 2 32)) "has an element that is not an integer")
    (check #:feature-weights '(1 -1) "has a negative element")
    (check #:feature-weights '(1 +inf.0) infinite-single)
    (refused read dmatrix ("#:qid decreases" "row: 2" "element: 1" "previous: 2")
             (dmatrix rows #:qid '(1 2 1 2)))
    (refused read dmatrix ("#:labels is not numeric" "type: 'string")
             (dmatrix rows #:labels (series '("a" "b" "c" "d") #:name "y")))
    (refused read dmatrix ("#:qid is not a series of integers")
             (dmatrix rows #:qid (series '(1.0 1.0 2.0 2.0) #:name "q")))
    (refused read csr->dmatrix ("#:labels has a missing value" "row: 1")
             (csr->dmatrix indptr indices entries 2 #:labels '(1 +nan.0 2 3)))
    (refused read dmatrix-set-label! ("xs has a missing value" "row: 1")
             (dmatrix-set-label! dm '(1 +nan.0 2 3)))
    (refused read dmatrix-set-weight! ("xs has a negative element" "row: 1")
             (dmatrix-set-weight! dm '(1 -1 2 3)))
    (refused read dmatrix-set-weight! ((string-append "xs " infinite-single) "row: 1")
             (dmatrix-set-weight! dm '(1 +inf.0 2 3))))

  (test-case "a gradient that is not a sequence of numbers"
    (define (train-with gradient hessian)
      (train dm #:rounds 1 #:verbosity 0
             #:objective-fn (lambda (_preds _dm) (values gradient hessian))))
    (define not-numbers "expected a list, vector, f32vector, flvector or Polars series")
    (define in-objective "the #:objective-fn argument of")
    (refused contract train (not-numbers "the gradient result of" in-objective) (train-with 5 ys))
    (refused contract train (not-numbers "the hessian result of" in-objective) (train-with ys #f))
    (refused read train ("the Hessian has an element that is not a real number")
             (train-with ys '(1 a 2 3)))
    (refused contract booster-train-one-iter! (not-numbers "4th argument of")
             (booster-train-one-iter! model 1 dm 5 ys))
    (refused contract booster-train-one-iter! (not-numbers "5th argument of")
             (booster-train-one-iter! model 1 dm ys 5))
    (refused read booster-train-one-iter! ("hessian has an element that is not a real number")
             (booster-train-one-iter! model 1 dm ys '(1 a 2 3))))

  (test-case "dataframe-column->f32vector"
    (define-syntax-parse-rule (check column problem)
      (refused contract dataframe-column->f32vector ("the column argument of" problem)
               (dataframe-column->f32vector frame column)))
    (check 3 "df has 3 columns, counted from 0")
    (check "z" "df has no column named \"z\"")
    (check 'a "expected a column's name or index")
    (check -1 "expected a column's name or index"))

  (test-case "a prediction needs the model's features"
    (define patterns
      '("X does not have the model's number of features" "features: 2" "columns: 3"))
    (check-refused 'read 'predict patterns (lambda () (predict model wide)))
    (check-refused 'read 'predict patterns (lambda () (predict model (dmatrix wide))))
    (check-refused 'read 'inplace-predict patterns (lambda () (inplace-predict model wide)))
    (refused read inplace-predict-csr ("number of features" "features: 2" "columns: 3")
             (inplace-predict-csr model (u64vector 0 1) (u32vector 0) (f32vector 1.0) 3))
    (refused read inplace-predict-columns ("columns does not have the model's number of features")
             (inplace-predict-columns model (make-list 3 (f32vector 1.0))))
    (define others (rows->dataframe rows '("a" "c")))
    (define differ
      '("X does not have the model's feature names"
        "expected: '(\"a\" \"b\")" "given: '(\"a\" \"c\")"
        "missing: '(\"b\")" "unexpected: '(\"c\")"))
    (check-refused 'read 'predict differ (lambda () (predict named-model others)))
    (check-refused 'read 'predict differ (lambda () (predict named-model (dmatrix others))))
    (check-refused 'read 'inplace-predict differ (lambda () (inplace-predict named-model others)))
    (refused read predict ("X does not have the model's feature names" "given: #f")
             (predict named-model dm)))

  (test-case "an evaluation set needs the training data's features"
    (define in-set '("#:evals does not have the model's" "evaluation set: \"valid\""))
    (check-refused 'read 'train (cons "feature names" in-set)
                   (lambda ()
                     (train (dmatrix frame #:labels "y") #:verbosity 0
                            #:evals (list (cons "valid" dm)))))
    (check-refused 'read 'train (list* "number of features" "features: 2" "columns: 3" in-set)
                   (lambda ()
                     (train dm #:verbosity 0
                            #:evals (list (cons "valid" (dmatrix wide #:labels '(1 2)))))))
    (define texts (rows->dataframe cells '("a" "b" "y")))
    (define broken
      (dataframe (list (series '("u") #:name "a") (series '(1.0) #:name "b")
                       (series '(1.0) #:name "y"))))
    (refused read train ("#:evals has a column that is not numeric" "column: \"a\""
                                                                    "evaluation set: \"valid\"")
             (train texts #:labels "y" #:verbosity 0 #:evals (list (cons "valid" broken))))))
