#lang racket/base

;; What categorical arguments, codes and data for a categorical model are refused, by
;; which function, and what #:validate-features? #f lets through.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-table)
           ffi/vector
           (only-in polars dataframe series)
           (only-in racket/dict in-dict)
           (only-in racket/flonum flvector)
           rackunit
           syntax/parse/define
           "../main.rkt"
           "categorical-table.rkt"
           "refusal.rkt")

  (define X (columns->table `(,@toy ("y" ,@toy-labels))))
  (define table (columns->table toy))

  (test-case "#:categorical names features, once, with categories of one kind"
    (define (check categorical #:columns [columns #f] . patterns)
      (define in-categorical (cons "the #:categorical argument of" patterns))
      (check-refused 'contract 'dmatrix in-categorical
                     (lambda () (dmatrix X #:categorical categorical #:columns columns)))
      (for ([(who train) (in-dict (list (cons 'train train) (cons 'cv cv)))])
        (check-refused 'contract who in-categorical
                       (lambda ()
                         (train X #:labels toy-labels #:categorical categorical #:columns columns)))))
    (check '("z") "X has no column named \"z\"")
    (check '("color" color) "column \"color\" is there twice")
    (check '("color" ("color" "a")) "column \"color\" is there twice")
    (check '("color") #:columns '(size) "#:columns does not have \"color\"")
    (check '(("color" "a" "b" "a")) "the categories of \"color\" have \"a\" twice")
    (check '((color "a" 1)) "the categories of \"color\" are not a list of strings, or of integers")
    (check '((color 1.5)) "the categories of \"color\" are not a list of strings, or of integers")
    (for ([categorical (in-list '("color" color 5 (5) (("color" . "red")) ((5 "a"))))])
      (check categorical "expected #t, or a list of column names and of pairs")))

  (test-case "#:categorical is for tables, and gives the types"
    (define codes "X is not a table or a DataFrame; give dmatrix codes, with \"c\" in #:feature-types")
    (for ([categorical (in-list '(#t ("a")))])
      (refused contract dmatrix (codes) (dmatrix '((1 2)) #:categorical categorical))
      (refused contract dmatrix (codes) (dmatrix (f32vector 1.0) #:ncol 1 #:categorical categorical))
      (refused contract train (codes) (train '((1 2)) #:labels '(1) #:categorical categorical))
      (refused contract cv (codes) (cv '((1 2)) #:labels '(1) #:categorical categorical))
      (refused contract dmatrix ("#:categorical and #:feature-types both say")
               (dmatrix (dataset-table '("a") '(("u"))) #:categorical categorical
                        #:feature-types '("c")))))

  (test-case "#:categorical does not name the column of another argument"
    (define-syntax-parse-rule (check keyword:keyword) ;; noqa
      (refused contract dmatrix
               ((format "#:categorical has \"color\", the column of ~a" 'keyword))
               (dmatrix X #:categorical '(("color" "red")) keyword 'color)))
    (check #:labels)
    (check #:weights)
    (check #:base-margin)
    (check #:qid)
    (check #:label-lower-bound)
    (check #:label-upper-bound)
    (refused contract train ("#:categorical has \"y\", the column of #:labels")
             (train X #:labels "y" #:categorical '(y)))
    (refused contract train ("#:categorical has \"size\", the column of #:weights")
             (train X #:labels "y" #:weights "size" #:categorical '("size")))
    (refused contract cv ("#:categorical has \"y\", the column of #:labels")
             (cv X #:labels "y" #:categorical '(y))))

  (test-case "a DMatrix has its categories already"
    (define dm (dmatrix table #:categorical #t #:labels toy-labels))
    (define model (fit dm #:rounds 1))
    (define made "X is a DMatrix, which has its data already")
    (refused contract train ("the #:categorical argument of" made) (train dm #:categorical #t))
    (refused contract train ("the #:unseen-category argument of" made)
             (train dm #:unseen-category 'missing))
    (refused contract cv ("the #:categorical argument of" made) (cv dm #:categorical #t))
    (refused contract cv ("the #:unseen-category argument of" made)
             (cv dm #:unseen-category 'missing))
    (refused contract predict ("the #:unseen-category argument of" made)
             (predict model dm #:unseen-category 'missing))
    (check-equal? (length (predict model dm #:unseen-category 'error)) 12)
    (for ([unseen (in-list '(#f missed "missing"))])
      (check-refused 'contract 'dmatrix '("the #:unseen-category argument of")
                     (lambda () (dmatrix table #:unseen-category unseen)))
      (check-refused 'contract 'inplace-predict '("the #:unseen-category argument of")
                     (lambda () (inplace-predict model table #:unseen-category unseen)))))

  (test-case "text without #:categorical is an error that names both ways out"
    (for ([categorical (in-list '(#f () ("size") (("size" 1))))])
      (check-refused 'read 'dmatrix
                     (list "X has a column that is not numeric; #:categorical #t makes it a feature"
                           "#:columns leaves it out" "column: \"color\"" "type: 'string")
                     (lambda ()
                       (dmatrix (dataset-table '("color" "size") '(("a" "b") (1 1)))
                                #:categorical categorical)))))

  (test-case "Polars columns that are neither text nor integers are not categorical"
    (define df (dataframe (list (series '(#t #f) #:name "b") (series '(1.0 2.0) #:name "x"))))
    (for ([(name dtype) (in-dict '(("b" . "'boolean") ("x" . "'float64")))])
      (check-refused 'read 'dmatrix
                     (list "X has a categorical column that is neither text nor integers"
                           (format "column: ~s" name) (string-append "type: " dtype))
                     (lambda () (dmatrix df #:categorical (list name))))
      (check-refused 'read 'dmatrix
                     (list "X has a column of another type than its categories" "'(0 1)")
                     (lambda () (dmatrix df #:categorical (list (list name 0 1)))))))

  (test-case "XGBoost trains exact trees and linear models on numbers only"
    (define dm (dmatrix table #:categorical #t #:labels toy-labels))
    (for ([params (in-list '(((tree_method . "exact")) ((booster . "gblinear"))))])
      (check-exn #rx"doesn't support categorical features" (lambda () (fit dm #:params params)))))

  (test-case "a categorical column has text or integers, and those of its categories"
    (define columns (dataset-table '("r" "t" "i") '((1.5 2.0) ("a" "b") (1 2))))
    (define neither "X has a categorical column that is neither text nor integers")
    (refused read dmatrix (neither "column: \"r\"" "type: 'real")
             (dmatrix columns #:categorical '("t" "r")))
    (define (check name type . categories)
      (check-refused 'read 'dmatrix
                     (list "X has a column of another type than its categories"
                           (format "column: ~s" name) type (format "categories: '~s" categories))
                     (lambda ()
                       (dmatrix columns #:columns (list name)
                                #:categorical (list (cons name categories))))))
    (check "r" "type: 'real" "1.5" "2.0")
    (check "r" "type: 'real" 1 2)
    (check "r" "type: 'real")
    (check "t" "type: 'string" 1 2)
    (check "i" "type: 'integer" "1" "2"))

  (define bad-codes (list 1.5 -1 16777216 -0.5 (expt 2.0 100)))

  (define (code-patterns feature row code)
    (list "has a code that is not an integer from 0 to 16777215" (format "feature: ~s" feature)
          (format "row: ~a" row) (format "code: ~a" (real->double-flonum code))))

  ;; Each kind of data with `code` in row 1 of feature 1, as a thunk by its function.
  (define (check-code-refused code #:missing [missing +nan.0])
    (define rows `((0.5 0) (1.5 ,code) (2.5 3)))
    (define cells (list 0.5 0.0 1.5 (real->double-flonum code) 2.5 3.0))
    (define types '("float" "c"))
    (define by-row (list->f32vector cells))
    (define by-column
      (list->f32vector (list 0.5 1.5 2.5 0.0 (real->double-flonum code) 3.0)))
    (define patterns (code-patterns 1 1 code))
    (define-syntax-parse-rule (check who argument ...)
      (check-refused 'read 'who patterns
                     (lambda () (who argument ... #:feature-types types #:missing missing))))
    (check dmatrix rows)
    (check dmatrix (list->vector (map list->vector rows)))
    (check dmatrix by-row #:ncol 2)
    (check dmatrix (apply flvector cells) #:ncol 2)
    (check csr->dmatrix (u64vector 0 2 4 6) (u32vector 0 1 0 1 0 1) by-row 2)
    (check csc->dmatrix (u64vector 0 3 6) (u32vector 0 1 2 0 1 2) by-column 3)
    (check columns->dmatrix
           (list (f32vector 0.5 1.5 2.5) (f32vector 0.0 (real->double-flonum code) 3.0)))
    (define columns
      (dataset-table '("x" "n") (list '(0.5 1.5 2.5) (list 0 code 3))))
    (when (or (exact-integer? code) (flonum? code))
      (check-refused 'read 'dmatrix (code-patterns "n" 1 code)
                     (lambda () (dmatrix (if (flonum? code)
                                             (dataset-table '("x" "n")
                                                            (list '(0.5 1.5 2.5) (list 0.0 code 3.0)))
                                             columns)
                                         #:feature-types types #:missing missing))))
    (check-refused 'read 'dmatrix-set-feature-types! patterns
                   (lambda () (dmatrix-set-feature-types! (dmatrix rows) types))))

  (test-case "codes are integers from 0 to 2^24 - 1, in every kind of data"
    (for ([code (in-list bad-codes)])
      (check-code-refused code))
    (define ok '((0 0) (1.5 16777215) (2.5 +nan.0)))
    (define dm (dmatrix ok #:feature-types '("q" "c")))
    (check-equal? (dmatrix-feature-types dm) '("q" "c")))

  (define codes-model
    (fit (dmatrix (columns->codes toy '(("color" "blue" "green" "red")))
                  #:labels toy-labels #:feature-types '("c" "float"))))

  (test-case "codes to predict from are checked too"
    (define (color-table cells)
      (dataset-table '("color" "size") (list cells '(1.0 2.0))))
    (for ([code (in-list bad-codes)])
      (define flcode (real->double-flonum code))
      (define rows `((0 1.0) (,code 2.0)))
      (define patterns (code-patterns 0 1 code))
      (for ([predict (in-list (list predict inplace-predict))]
            [who (in-list '(predict inplace-predict))])
        (check-refused 'read who patterns (lambda () (predict codes-model rows)))
        (check-refused 'read who patterns
                       (lambda () (predict codes-model (f32vector 0.0 1.0 flcode 2.0) #:ncol 2)))
        (check-refused 'read who (code-patterns "color" 1 code)
                       (lambda () (predict codes-model (color-table (list 0.0 flcode))))))
      (refused read inplace-predict-csr ("has a code" "feature: 0" "row: 1")
               (inplace-predict-csr codes-model (u64vector 0 2 4) (u32vector 0 1 0 1)
                                    (f32vector 0.0 1.0 flcode 2.0) 2))
      (refused read inplace-predict-columns ("columns has a code" "feature: 0" "row: 1")
               (inplace-predict-columns codes-model
                                        (list (f32vector 0.0 flcode) (f32vector 1.0 2.0)))))
    (define rows '((0 1.0) (2 2.0)))
    (define expected (predict codes-model rows))
    (check-equal? (predict codes-model (color-table '(0 2))) expected)
    (check-equal? (predict codes-model (color-table '(0.0 2.0))) expected)
    (check-equal? (inplace-predict codes-model rows) expected))

  (test-case "#:missing may mark a missing code"
    (define rows '((0 1.0) (-1 2.0)))
    (check-equal? (dmatrix->list (dmatrix rows #:feature-types '("c" "q") #:missing -1))
                  '((0.0 1.0) (+nan.0 2.0)))
    (check-equal? (predict codes-model rows #:missing -1)
                  (predict codes-model '((0 1.0) (+nan.0 2.0))))
    (define entries (f32vector 0.0 1.0 -1.0 2.0))
    (define-values (indptr indices) (values (u64vector 0 2 4) (u32vector 0 1 0 1)))
    (define columns (list (f32vector 0.0 -1.0) (f32vector 1.0 2.0)))
    (check-equal? (inplace-predict-csr codes-model indptr indices entries 2 #:missing -1)
                  (predict codes-model rows #:missing -1))
    (check-equal? (inplace-predict-columns codes-model columns #:missing -1)
                  (predict codes-model rows #:missing -1))
    (for ([dm (in-list
               (list (csr->dmatrix indptr indices entries 2 #:missing -1 #:feature-types '("c" "q"))
                     (csc->dmatrix indptr indices (f32vector 0.0 -1.0 1.0 2.0) 2 #:missing -1
                                   #:feature-types '("c" "q"))
                     (columns->dmatrix columns #:missing -1 #:feature-types '("c" "q"))))])
      (check-equal? (dmatrix->list dm) '((0.0 1.0) (+nan.0 2.0)))))

  (test-case "a malformed sparse matrix is refused as one, not for its codes"
    (refused read csr->dmatrix () (csr->dmatrix (u64vector 0 9) (u32vector 0) (f32vector 1.5) 1
                                                #:feature-types '("c")))
    (refused read csc->dmatrix () (csc->dmatrix (u64vector 0 9) (u32vector 0) (f32vector 1.5) 1
                                                #:feature-types '("c")))
    (define one-code (fit (dmatrix '((0) (1)) #:labels '(0 1) #:feature-types '("c")) #:rounds 1))
    (refused read inplace-predict-csr ()
             (inplace-predict-csr one-code (u64vector 0 9) (u32vector 0) (f32vector 1.5) 1)))

  (test-case "the types of a DMatrix with categories keep each \"c\""
    (define dm (dmatrix table #:categorical #t))
    (for ([types (in-list '(() ("float" "float") ("c" "c") ("float" "c")))])
      (check-refused 'read 'dmatrix-set-feature-types!
                     '("would change which features of a DMatrix with categories are \"c\"")
                     (lambda () (dmatrix-set-feature-types! dm types))))
    (dmatrix-set-feature-types! dm '("c" "q"))
    (check-equal? (dmatrix-feature-types dm) '("c" "q"))
    (define codes (dmatrix '((0 1.5) (1 2.5))))
    (dmatrix-set-feature-types! codes '("c" "float"))
    (dmatrix-set-feature-types! codes '("float" "float"))
    (check-equal? (dmatrix-feature-types codes) '("float" "float")))

  (test-case "the attribute that has the categories can be read and deleted, not set"
    (define key "xgboost-rkt:categories")
    (define (copy-attributes! from to)
      (for ([name (in-list (booster-attr-names from))])
        (booster-set-attr! to name (booster-attr from name))))
    (define model (fit table #:categorical #t))
    (define other (fit (columns->table `(("color" ,@(map (lambda (_) "blue") toy-labels))
                                         ("size" ,@sizes)))
                       #:categorical #t))
    (define blue (columns->table '(("color" "blue") ("size" 1.0))))
    (define expected (predict other blue))
    (define wrong "another model's would give wrong codes; booster-delete-attr! removes them")
    (refused contract booster-set-attr! (wrong) (copy-attributes! model other))
    (for ([same (in-list (list key (string-append key "\0") (string-append key "\0a")))])
      (refused contract booster-set-attr! (wrong) (booster-set-attr! other same "[]")))
    (check-equal? (predict other blue) expected)
    (refused contract booster-set-attr! ("expected a string") (booster-set-attr! other 'a "b"))
    (booster-set-attr! other (string-append key "2") "b")
    (check-equal? (booster-attr-names other) (list key (string-append key "2")))
    (booster-delete-attr! other key)
    (check-false (booster-attr other key))
    (check-equal? (booster-categories other) '())
    (check-equal? (predict other '((0 1.0))) expected)))
