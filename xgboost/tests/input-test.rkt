#lang racket/base

;; Laws of the constructors, of training and of prediction on every input.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table load-dataset-table)
           ffi/vector
           (only-in polars dataframe head polars-null series)
           (only-in racket/file make-temporary-file)
           (only-in racket/flonum flvector)
           (only-in racket/list append* first make-list remove-duplicates second)
           (only-in racket/match match-lambda)
           (only-in racket/runtime-path define-runtime-module-path-index)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           (only-in "../foreign.rkt" dmatrix-get-float-info)
           "../main.rkt"
           "input-kinds.rkt"
           "python-fixture.rkt")

  (define-runtime-module-path-index main "../main.rkt")
  (define-runtime-module-path-index input "../core/input.rkt")

  (define (params-of fixture)
    (map (match-lambda [(list key value) (cons key value)]) (fixture-ref fixture 'params)))

  (define rows
    '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 +nan.0 0.0) (0.5 3.0 2.0)
      (4.0 2.0 1.0) (1.5 1.5 +nan.0) (2.5 3.5 1.5) (0.0 1.0 0.0)))
  (define ys '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0))
  (define outputs
    '(value margin contribs approx-contribs interactions approx-interactions leaf))

  (define (fit X
               #:ncol [ncol #f]
               #:labels [labels ys]
               #:weights [weights #f]
               #:params [params '()]
               #:rounds [rounds 5]
               #:evals [evals '()])
    (train X
           #:ncol ncol
           #:labels labels
           #:weights weights
           #:evals evals
           #:params (append '((verbosity . 0) (max_depth . 3)) params)
           #:rounds rounds))

  (define (fit-matrix dm #:params [params '()] #:rounds [rounds 5] #:evals [evals '()])
    (train dm
           #:evals evals
           #:params (append '((verbosity . 0) (max_depth . 3)) params)
           #:rounds rounds))

  ;; -------------------------------------------------------------------------
  ;; Every kind of input is the same data

  (define matrix-kinds
    (append
     (for/list ([k (in-list data-kinds)])
       (cons (kind-name k)
             (lambda (matrix labels weights)
               (define-values (X ncol) (kind-input k matrix))
               (dmatrix X #:ncol ncol #:labels labels #:weights weights))))
     (list
      (cons 'csr
            (lambda (matrix labels weights)
              (define-values (indptr indices values) (rows->csr matrix))
              (csr->dmatrix indptr indices values (length (first matrix))
                            #:labels labels #:weights weights)))
      (cons 'csc
            (lambda (matrix labels weights)
              (define-values (indptr indices values) (rows->csc matrix))
              (csc->dmatrix indptr indices values (length matrix)
                            #:labels labels #:weights weights)))
      (cons 'columns
            (lambda (matrix labels weights)
              (columns->dmatrix (rows->columns matrix) #:labels labels #:weights weights))))))

  (for ([name (in-list '("regression" "binary"))])
    (test-case (string-append "L1: training on any kind of input gives Python's " name)
      (define fixture (read-fixture name))
      (define (matrix-of set make)
        (make (fixture-ref fixture set 'rows)
              (fixture-ref fixture set 'labels)
              (fixture-weights fixture set)))
      (define by-kind
        (for/list ([entry (in-list matrix-kinds)])
          (define make (cdr entry))
          (define model
            (train (matrix-of 'train make)
                   #:params (params-of fixture)
                   #:rounds (fixture-value fixture 'training 'rounds)))
          (define predictions (predict model (matrix-of 'eval make)))
          (check-false (python-difference (format "~a eval from ~a" name (car entry))
                                          (fixture-ref fixture 'training 'predictions 'eval)
                                          predictions))
          predictions))
      (for ([predictions (in-list by-kind)]
            [entry (in-list matrix-kinds)])
        (check-equal? predictions (first by-kind) (symbol->string (car entry))))))

  (test-case "L2: train on raw data is train on its DMatrix"
    (define weights '(1 2 1 2 1 2 1 2))
    (for ([k (in-list data-kinds)])
      (define-values (X ncol) (kind-input k rows))
      (define dm (dmatrix X #:ncol ncol #:labels ys #:weights weights))
      (check-equal? (predict (fit X #:ncol ncol #:weights weights) X #:ncol ncol)
                    (predict (fit-matrix dm) dm)
                    (format "~a" (kind-name k)))))

  (test-case "L3: predict and inplace-predict agree"
    (define-values (indptr indices values) (rows->csr rows))
    (define columns (rows->columns rows))
    (define unnamed (fit rows))
    (for ([output (in-list '(value margin))])
      (define expected (predict unnamed rows #:output output))
      (for ([k (in-list data-kinds)])
        (define-values (X ncol) (kind-input k rows))
        (define model (fit X #:ncol ncol))
        (check-equal? (predict model X #:ncol ncol #:output output) expected)
        (check-equal? (inplace-predict model X #:ncol ncol #:output output) expected))
      (check-equal? (inplace-predict-csr unnamed indptr indices values 3 #:output output) expected)
      (check-equal? (inplace-predict-columns unnamed columns #:output output) expected)))

  (test-case "L4: predict on raw data is predict on its DMatrix, for every output"
    (define model (fit rows))
    (for* ([k (in-list data-kinds)]
           [output (in-list outputs)])
      (define-values (X ncol) (kind-input k rows))
      (check-equal? (predict model X #:ncol ncol #:output output)
                    (predict model (dmatrix X #:ncol ncol) #:output output)
                    (format "~a ~a" (kind-name k) output))))

  (test-case "L5: a DMatrix holds the rows it was made from"
    (define generator (make-pseudo-random-generator))
    (parameterize ([current-pseudo-random-generator generator])
      (random-seed 49)
      (for ([_ (in-range 30)])
        (define ncol (add1 (random 6)))
        (define matrix
          (for/list ([_ (in-range (add1 (random 40)))])
            (for/list ([_ (in-range ncol)])
              (if (zero? (random 5)) +nan.0 (/ (- (random 400) 200.0) 4.0)))))
        (for ([entry (in-list matrix-kinds)])
          (define dm ((cdr entry) matrix #f #f))
          (check-equal? (dmatrix->list dm) matrix (symbol->string (car entry)))
          (check-equal? (list (dmatrix-rows dm) (dmatrix-cols dm)) (list (length matrix) ncol))))))

  (test-case "rows that change while they are read are refused, or read as they were"
    (define cells '((1.0 2.0) (3.0 4.0) (5.0 6.0)))
    (for* ([changed (in-list '((7.0) (7.0 8.0 9.0) ()))]
           [reads (in-range 20)])
      (define left reads)
      (define X
        (impersonate-vector (list->vector cells)
                            (lambda (_v i row)
                              (cond
                                [(not (= i 1)) row]
                                [(zero? left) changed]
                                [else (set! left (sub1 left)) row]))
                            (lambda (_v _i row) row)))
      (define read (with-handlers ([exn:fail:contract? exn-message]) (dmatrix->list (dmatrix X))))
      (if (string? read)
          (check-regexp-match #rx"^dmatrix: .*row" read)
          (check-equal? read cells (format "~a after ~a reads" changed reads)))))

  ;; -------------------------------------------------------------------------
  ;; Metadata

  (define (float-info dm field)
    (f32vector->list (dmatrix-get-float-info dm field)))

  (define four-rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))

  (define-values (four-indptr four-indices four-values) (rows->csr four-rows))
  (define-values (four-column-indptr four-rows-indices four-column-values) (rows->csc four-rows))

  (define constructors
    (hash 'dmatrix (make-keyword-procedure
                    (lambda (kws args) (keyword-apply dmatrix kws args (list four-rows))))
          'csr->dmatrix
          (make-keyword-procedure
           (lambda (kws args)
             (keyword-apply csr->dmatrix kws args (list four-indptr four-indices four-values 2))))
          'csc->dmatrix
          (make-keyword-procedure
           (lambda (kws args)
             (keyword-apply csc->dmatrix kws args
                            (list four-column-indptr four-rows-indices four-column-values 4))))
          'columns->dmatrix
          (make-keyword-procedure
           (lambda (kws args)
             (keyword-apply columns->dmatrix kws args (list (rows->columns four-rows)))))))

  (define bounds '(1.0 2.0 3.0 +inf.0))

  (test-case "L6: a metadata keyword does what its setter does"
    (for ([(name make) (in-hash constructors)])
      (define-syntax-parse-rule (check-same (keyword value) set! get)
        (let ([dm (make)])
          (set! dm value)
          (check-equal? (get (make keyword value)) (get dm) (format "~a ~a" name 'keyword))
          (check-false (equal? (get dm) (get (make))))))
      (check-same (#:labels '(1 0 2 1/2)) dmatrix-set-label! dmatrix-label)
      (check-same (#:weights (vector 1 0 2 1/2)) dmatrix-set-weight! dmatrix-weight)
      (check-same (#:base-margin (flvector 1.0 0.0 -2.0 0.5))
                  dmatrix-set-base-margin! dmatrix-base-margin)
      (check-same (#:group '(1 3)) dmatrix-set-group! dmatrix-group-ptr)
      (check-same (#:feature-names '("a" "b")) dmatrix-set-feature-names! dmatrix-feature-names)
      (check-same (#:feature-types '("int" "q")) dmatrix-set-feature-types! dmatrix-feature-types)
      (check-equal? (float-info (make #:feature-weights '(1/2 2)) "feature_weights") '(0.5 2.0))
      (define (survival dm)
        (define params '((objective . "survival:aft") (min_child_weight . 0)))
        (predict (fit-matrix dm #:params params) dm))
      (define by-setter (make))
      (dmatrix-set-label-lower-bound! by-setter '(1 2 3 4))
      (dmatrix-set-label-upper-bound! by-setter bounds)
      (check-equal? (survival (make #:label-lower-bound '(1 2 3 4) #:label-upper-bound bounds))
                    (survival by-setter))))

  (test-case "a per-row keyword takes any sequence, or a column of a table or DataFrame"
    (define cells '(1.0 0.0 2.0 0.5))
    (for ([labels (in-list (list cells
                                 '(1 0 2 1/2)
                                 (list->vector cells)
                                 (list->f32vector cells)
                                 (apply flvector cells)
                                 (series cells #:name "y")))])
      (check-equal? (dmatrix-label (dmatrix four-rows #:labels labels)) cells))
    (define names '("a" "b" "y" "w" "m" "lo" "hi" "q"))
    (define wide
      (for/list ([row (in-list four-rows)] [y (in-list cells)] [q (in-list '(1 1 4 4))])
        (append row (list y (+ y 1.0) (* 2 y) y (+ y 2.0) q))))
    (define columns (apply map list wide))
    (for ([X (in-list (list (dataset-table names columns)
                            (dataframe (for/list ([column (in-list columns)]
                                                  [name (in-list names)])
                                         (series column #:name name)))))])
      (define dm
        (dmatrix X #:labels "y" #:weights 'w #:base-margin "m"
                 #:label-lower-bound "lo" #:label-upper-bound 'hi #:columns '(b a)
                 #:feature-types '("float" "q")))
      (check-equal? (dmatrix->list dm) (map reverse four-rows))
      (check-equal? (dmatrix-feature-names dm) '("b" "a"))
      (check-equal? (dmatrix-feature-types dm) '("float" "q"))
      (check-equal? (dmatrix-label dm) cells)
      (check-equal? (dmatrix-weight dm) (map add1 cells))
      (check-equal? (dmatrix-base-margin dm) (map (lambda (y) (* 2 y)) cells))
      (define ranked (dmatrix X #:labels "y" #:qid "q" #:weights '(1 2)))
      (check-equal? (dmatrix-feature-names ranked) '("a" "b" "w" "m" "lo" "hi"))
      (check-equal? (dmatrix-group-ptr ranked) '(0 2 4))))

  (test-case "L7: query ids and group sizes describe the same queries"
    (define five '((1.0 0.0) (2.0 1.0) (0.5 1.0) (1.5 0.0) (3.0 0.5)))
    (define (rank #:group [group #f] #:qid [qid #f])
      (define dm (dmatrix five #:labels '(0 1 0 1 2) #:weights '(1 3) #:group group #:qid qid))
      (check-equal? (dmatrix-group-ptr dm) '(0 2 5))
      (predict (fit-matrix dm #:params '((objective . "rank:ndcg") (min_child_weight . 0))) dm))
    (define by-group (rank #:group '(2 3)))
    (for ([ids (in-list (list '(3 3 7 7 7) (vector 3 3 7 7 7) (u32vector 3 3 7 7 7)
                              (series '(3 3 7 7 7) #:name "q")))])
      (check-equal? (rank #:qid ids) by-group))
    (check-equal? (rank #:group (u32vector 2 3)) by-group)
    (check-true (> (length (remove-duplicates by-group)) 1)))

  (test-case "L8: training goes on from a margin, with one or several values per row"
    (for ([params (in-list '(() ((objective . "multi:softprob") (num_class . 3))))])
      (define labels (if (null? params) ys '(0 1 2 0 1 2 0 1)))
      (define dm (dmatrix rows #:labels labels))
      (define margin (predict (fit-matrix dm #:params params) dm #:output 'margin))
      (check-equal? (length margin) (if (null? params) 8 24))
      (define by-setter (dmatrix rows #:labels labels))
      (dmatrix-set-base-margin! by-setter margin)
      (define by-keyword (dmatrix rows #:labels labels #:base-margin margin))
      (check-equal? (dmatrix-base-margin by-keyword) margin)
      (define (continued matrix)
        (predict (fit-matrix matrix #:params params) matrix))
      (check-equal? (continued by-keyword) (continued by-setter))
      (check-false (equal? (continued by-keyword) (continued dm)))))

  (test-case "L9: data without rows keeps its names and width, and predicts nothing"
    (define names '("a" "b" "c"))
    (define empty-table (dataset-table names '(() () ())))
    (define empty-frame (head (rows->dataframe rows names) 0))
    (define named (fit (rows->table rows names)))
    (for ([X (in-list (list empty-table empty-frame (f32vector) (flvector)))]
          [ncol (in-list '(#f #f 3 3))])
      (define dm (dmatrix X #:ncol ncol #:labels '() #:weights '() #:base-margin '()))
      (check-equal? (list (dmatrix-rows dm) (dmatrix-cols dm)) '(0 3))
      (check-equal? (dmatrix-feature-names dm) (if ncol '() names))
      (define model (if ncol (fit rows) named))
      (check-equal? (predict model dm) '())
      (check-equal? (predict model X #:ncol ncol) '())
      (check-equal? (inplace-predict model X #:ncol ncol) '())
      (check-equal? (f32vector-length (inplace-predict model X #:ncol ncol #:as 'f32vector)) 0))
    (check-equal? (dmatrix-rows (dmatrix empty-table #:labels "c" #:group '())) 0)
    (check-equal? (dmatrix-rows (dmatrix empty-table #:labels "c" #:qid '())) 0)
    (check-equal? (dmatrix-rows (columns->dmatrix (list (f32vector) (f32vector)) #:labels '())) 0)
    (check-equal? (inplace-predict-columns (fit rows) (make-list 3 (f32vector))) '()))

  ;; -------------------------------------------------------------------------
  ;; Values

  (define (stored x #:missing [missing +nan.0])
    (define readers
      (list (lambda () (dmatrix (list (list x)) #:missing missing))
            (lambda () (dmatrix (vector (vector x)) #:missing missing))
            (lambda () (dmatrix (flvector (real->double-flonum x)) #:ncol 1 #:missing missing))))
    (define cells (for/list ([read (in-list readers)]) (first (first (dmatrix->list (read))))))
    (check-equal? cells (make-list 3 (first cells)))
    (first cells))

  (test-case "L10: numbers become the nearest 32-bit float, ties to even"
    (check-equal? (stored (add1 (expt 2 24))) 16777216.0)
    (check-equal? (stored (+ 3 (expt 2 24))) 16777220.0)
    (check-equal? (stored 1/3) 0.3333333432674408)
    (check-equal? (stored (- (expt 10 30))) -1.0000000150474662e30)
    (check-equal? (stored 3.4028235677973362e38) 3.4028234663852886e38)
    (check-equal? (stored 1e-50) 0.0))

  (test-case "L10: a missing value matches itself, whatever its precision"
    (for ([missing (in-list '(0.1 -1 1/2 0 1e30))])
      (check-equal? (stored missing #:missing missing) +nan.0)
      (check-equal? (stored 7 #:missing missing) 7.0))
    (define columns (list (f32vector 0.1 1.0 -1.0)))
    (check-equal? (dmatrix->list (columns->dmatrix columns #:missing 0.1))
                  '((+nan.0) (1.0) (-1.0)))
    (check-equal? (dmatrix->list (columns->dmatrix columns #:missing -1))
                  (dmatrix->list (columns->dmatrix columns #:missing -1.0)))
    (check-equal? (dmatrix->list
                   (csr->dmatrix (u64vector 0 1 2) (u32vector 0 0) (f32vector 0.1 -1.0) 1
                                 #:missing -1))
                  '((0.10000000149011612) (+nan.0)))
    (check-equal? (dmatrix->list
                   (csc->dmatrix (u64vector 0 2) (u32vector 0 1) (f32vector 0.1 -1.0) 2
                                 #:missing 0.1))
                  '((+nan.0) (-1.0))))

  (test-case "a prediction has the training data's missing values"
    (define with-marks
      (for/list ([row (in-list rows)])
        (for/list ([x (in-list row)]) (if (eqv? x +nan.0) 1/10 x))))
    (define model (fit rows))
    (define expected (predict model rows))
    (define-values (indptr indices values) (rows->csr with-marks))
    (check-equal? (predict model with-marks #:missing 1/10) expected)
    (check-equal? (inplace-predict model with-marks #:missing 1/10) expected)
    (check-equal? (inplace-predict-csr model indptr indices values 3 #:missing 1/10) expected)
    (check-equal? (inplace-predict-columns model (rows->columns with-marks) #:missing 1/10)
                  expected)
    (check-equal? (predict (train with-marks #:labels ys #:missing 1/10 #:rounds 5
                                  #:max-depth 3 #:verbosity 0)
                           rows)
                  expected))

  (test-case "infinities are data where they are what is missing"
    (define cells '((1.0 +inf.0) (+inf.0 2.0)))
    (for ([k (in-list data-kinds)])
      (define-values (X ncol) (kind-input k cells))
      (check-equal? (dmatrix->list (dmatrix X #:ncol ncol #:missing +inf.0))
                    '((1.0 +nan.0) (+nan.0 2.0)))))

  (test-case "missing markers of tables and DataFrames are missing in rows too"
    (check-equal? (dmatrix->list (dmatrix (list (list 1 dataset-missing polars-null))))
                  '((1.0 +nan.0 +nan.0))))

  (test-case "a boolean Polars column is 1 and 0, an integer one its integers"
    (define X
      (dataframe (list (series '(#t #f) #:name "flag")
                       (series (list 5 polars-null) #:name "count")
                       (series '(0.5 1.5) #:name "size"))))
    (define dm (dmatrix X))
    (check-equal? (dmatrix->list dm) '((1.0 5.0 0.5) (0.0 +nan.0 1.5)))
    (check-equal? (dmatrix-feature-types dm) '("i" "int" "float"))
    (check-equal? (dmatrix-label (dmatrix X #:labels "flag")) '(1.0 0.0)))

  (test-case "the Polars conversions give NaN for a null"
    (define cells (list 1 polars-null 3))
    (define X (dataframe (list (series cells #:name "a") (series '("x" "y" "z") #:name "b"))))
    (for ([got (in-list (list (series->f32vector (series cells #:name "a"))
                              (dataframe-column->f32vector X "a")
                              (dataframe-column->f32vector X 0)))])
      (check-equal? (f32vector->list got) '(1.0 +nan.0 3.0)))
    (check-exn #rx"^dataframe-column->f32vector: the column is not numeric.*column: \"b\""
               (lambda () (dataframe-column->f32vector X 1)))
    (check-exn #rx"^dataframe-column->f32vector: column index is out of range"
               (lambda () (dataframe-column->f32vector X 2)))
    (check-exn #rx"^series->f32vector: the series is not numeric"
               (lambda () (series->f32vector (series '("x") #:name "a")))))

  ;; -------------------------------------------------------------------------
  ;; Feature names

  (define feature-names '("height" "width" "depth"))

  (define (round-trips model)
    (define file (make-temporary-file "xgboost-names-~a.ubj"))
    (dynamic-wind
     void
     (lambda ()
       (save-model model file)
       (list (load-model file)
             (~> model booster->model-bytes model-bytes->booster)
             (~> model booster->bytes bytes->booster)))
     (lambda () (delete-file file))))

  (test-case "L11: names and types reach the DMatrix, the model, and its copies"
    (for ([X (in-list (list (rows->table rows feature-names)
                            (rows->dataframe rows feature-names)))])
      (define dm (dmatrix X #:labels ys))
      (check-equal? (dmatrix-feature-names dm) feature-names)
      (check-equal? (dmatrix-feature-types dm) (make-list 3 "float"))
      (for ([model (in-list (cons (fit-matrix dm #:rounds 0) (round-trips (fit X))))])
        (check-equal? (booster-feature-names model) feature-names)
        (check-equal? (booster-feature-types model) (make-list 3 "float")))
      (check-regexp-match #rx"height" (first (booster-dump (fit X)))))
    (check-equal? (dmatrix-feature-types (dmatrix (dataset-table '("n" "x") '((1 2) (1.0 2.0)))))
                  '("int" "float"))
    (define renamed (dmatrix (rows->table rows feature-names) #:feature-names '("a" "b" "c")))
    (check-equal? (dmatrix-feature-names renamed) '("a" "b" "c"))
    (check-equal? (booster-feature-names (fit rows)) '()))

  (test-case "L11: training step by step names the model too"
    (define dm (dmatrix (rows->table rows feature-names) #:labels ys))
    (define unnamed (dmatrix rows #:labels ys))
    (define gradient (make-list 8 1.0))
    (for ([step! (in-list (list (lambda (b d) (booster-update-one-iter! b 0 d))
                                (lambda (b d) (booster-train-one-iter! b 0 d gradient gradient))
                                (lambda (b d) (booster-eval-one-iter b 0 (list (cons "x" d))))))])
      (define model (fit-matrix unnamed #:rounds 1))
      (step! model unnamed)
      (check-equal? (booster-feature-names model) '())
      (step! model dm)
      (check-equal? (booster-feature-names model) feature-names)
      (check-exn #rx"does not have the model's feature names" (lambda () (step! model unnamed)))))

  (test-case "names select, order and check the columns to predict from"
    (define table (rows->table (map cons ys rows) (cons "y" feature-names)))
    (define model (fit table #:labels "y"))
    (define expected (predict model (dmatrix table #:labels "y")))
    (check-equal? (predict model table #:columns (booster-feature-names model)) expected)
    (check-equal? (inplace-predict model table #:columns feature-names) expected)
    (check-equal? (predict model rows) expected)
    (define shuffled (rows->table rows '("width" "height" "depth")))
    (for ([predict (in-list (list predict inplace-predict))])
      (check-exn #rx"X does not have the model's feature names"
                 (lambda () (predict model shuffled)))
      (check-equal? (predict model shuffled #:validate-features? #f) expected))
    (check-exn #rx"X does not have the model's feature names"
               (lambda () (predict model (dmatrix rows))))
    (check-equal? (predict model (dmatrix rows) #:validate-features? #f) expected)
    (define bracketed (rows->table rows '("a[0]" "b" "c")))
    (check-equal? (predict model bracketed #:validate-features? #f) expected)
    (check-equal? (dmatrix-feature-names (dmatrix bracketed #:feature-names feature-names))
                  feature-names))

  (test-case "a DMatrix may be narrower than the model, and raw data may not"
    (define model (fit rows))
    (define narrow (map (lambda (row) (list (first row) (second row))) rows))
    (check-equal? (predict model (dmatrix narrow))
                  (predict model (map (lambda (row) (append row '(+nan.0))) narrow)))
    (check-exn #rx"X does not have the model's number of features"
               (lambda () (predict model narrow))))

  (test-case "L12: a table or DataFrame as an evaluation set is the DMatrix made from it"
    (define names '("a" "b" "c" "y" "w"))
    (define cells (for/list ([row (in-list rows)] [y (in-list ys)] [w (in-naturals 1)])
                    (append row (list y w))))
    (for ([convert (in-list (list rows->table rows->dataframe))])
      (define X (convert cells names))
      (define by-hand (dmatrix X #:labels "y" #:weights "w" #:columns '("c" "a")))
      (define model
        (train X #:labels "y" #:weights "w" #:columns '("c" "a") #:rounds 3 #:max-depth 2
               #:params '((verbosity . 0) (eval_metric . "rmse"))
               #:evals (list (cons "same" X) (cons "matrix" by-hand))))
      (define cached (second (booster-cache model)))
      (check-equal? (dmatrix-feature-names cached) '("c" "a"))
      (check-equal? (dmatrix-weight cached) (dmatrix-weight by-hand))
      (define scores
        (parse-eval-line
         (booster-eval-one-iter model 3 (list (cons "same" cached) (cons "matrix" by-hand)))))
      (check-equal? (hash-ref scores "same-rmse") (hash-ref scores "matrix-rmse"))))

  ;; -------------------------------------------------------------------------
  ;; #:params

  (test-case "#:params takes a hash or pairs, of every kind of value"
    (define expected (predict (fit rows) rows))
    (for ([params (in-list (list (hash 'verbosity 0 'max_depth 3)
                                 '((verbosity . 0) (max_depth . 3))
                                 '(("verbosity" . "0") ("max_depth" . "3"))
                                 '((#:verbosity . 0) (max-depth . 3))
                                 '((verbosity . 0) (max_depth . 3) (eta . 3/10)
                                   (tree_method . hist) (validate_parameters . #t)
                                   (interaction_constraints . "[[0, 1, 2]]"))))])
      (check-equal? (predict (train rows #:labels ys #:params params #:rounds 5) rows) expected))
    (define scored
      (train rows #:labels ys #:rounds 1
             #:params '((verbosity . 0) (eval_metric . "rmse") (eval_metric . "mae"))))
    (define line
      (booster-eval-one-iter scored 0 (list (cons "x" (dmatrix rows #:labels ys)))))
    (check-equal? (sort (hash-keys (parse-eval-line line)) string<?) '("x-mae" "x-rmse")))

  ;; -------------------------------------------------------------------------
  ;; The documented examples

  (test-case "the examples of the reference"
    (check-equal? (dmatrix->list (dmatrix '((1.0 2.0) (3.0 +nan.0)) #:labels '(0 1)))
                  '((1.0 2.0) (3.0 +nan.0)))
    (check-equal? (dmatrix->list (dmatrix (f32vector 1.0 2.0 3.0 4.0) #:ncol 2))
                  '((1.0 2.0) (3.0 4.0)))
    (define cars (dmatrix (load-dataset-table 'mtcars) #:labels "mpg" #:columns '("wt" "hp")))
    (check-equal? (list (dmatrix-rows cars) (dmatrix-feature-names cars)) '(32 ("wt" "hp")))
    (check-equal? (dmatrix-group-ptr
                   (dmatrix '((1.0) (2.0) (3.0)) #:labels '(1 0 2) #:group '(1 2)))
                  '(0 1 3)))

  ;; -------------------------------------------------------------------------
  ;; Modules

  (test-case "L15: core/input.rkt does not import ffi/unsafe"
    (define imported
      (for*/list ([phase (in-list (module->imports (module-path-index-resolve input)))]
                  [module (in-list (cdr phase))])
        (resolved-module-path-name (module-path-index-resolve module))))
    (define (path-of module)
      (resolved-module-path-name (module-path-index-resolve (module-path-index-join module #f))))
    (check-not-false (member (path-of 'ffi/vector) imported))
    (check-false (member (path-of 'ffi/unsafe) imported)))

  (define old-names
    '(make-dmatrix
      make-dmatrix-from-csr
      make-dmatrix-from-csc
      make-dmatrix-from-columnar
      make-dmatrix-from-uri
      dataframe->dmatrix
      make-booster
      predict-from-dense
      predict-from-csr
      predict-from-columnar
      save-model-to-bytes
      load-model-from-bytes
      eval-one-iter
      xgboost-get-global-config))

  (define exported
    (let-values ([(variables macros) (module->exports (module-path-index-resolve main))])
      (for*/list ([phase (in-list (append variables macros))]
                  [export (in-list (cdr phase))])
        (car export))))

  (test-case "L16: no renamed function is exported under its old name"
    (check-not-false (memq 'train exported))
    (check-equal? (filter (lambda (name) (memq name exported)) old-names) '())))
