#lang racket/base

;; What a quantile DMatrix refuses, where XGBoost would fail with a message of its own, or
;; give wrong numbers.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/dict in-dict)
           (only-in racket/list first list-set make-list take)
           (only-in racket/string string-prefix?)
           rackunit
           "../main.rkt"
           "categorical-table.rkt"
           "fixtures.rkt"
           "input-kinds.rkt"
           "quantile-data.rkt"
           "refusal.rkt")

  (define rows (random-rows 100 #:seed 1))
  (define ys (map row->label rows))
  (define rows-test (random-rows 30 #:seed 2))
  (define ys-test (map row->label rows-test))
  (define columns (rows->columns rows))
  (define-values (indptr indices entries) (rows->csr rows))
  (define-values (indptr-csc indices-csc entries-csc) (rows->csc rows))

  (define dtrain (quantile-dmatrix rows #:labels ys #:max-bin 16))
  (define same-bins (quantile-dmatrix rows-test #:labels ys-test #:ref dtrain))
  (define other-bins (quantile-dmatrix rows-test #:labels ys-test #:max-bin 16))
  (define plain (dmatrix rows #:labels ys))
  (define typed (quantile-dmatrix rows #:labels ys #:feature-types types))
  (define named (quantile-dmatrix (rows->table rows) #:labels ys))

  (define (fit dm
               #:params [params '((max_bin . 16))]
               #:evals [evals '()]
               #:from [from #f]
               #:rounds [rounds 2]
               #:callbacks [callbacks '()])
    (train dm #:params (append params quiet) #:rounds rounds #:evals evals #:from from
           #:callbacks callbacks #:verbose-eval #f))

  (test-case "#:max-bin is an integer of at least 2, and that of #:ref"
    (for ([max-bin (in-list '(1 0 -3 2.0 "64" 2147483648 #t))])
      (refused contract quantile-dmatrix ["#:max-bin" "an integer from 2 to 2147483647"]
               (quantile-dmatrix rows #:max-bin max-bin))
      (refused contract csr->quantile-dmatrix ["#:max-bin"]
               (csr->quantile-dmatrix indptr indices entries 4 #:max-bin max-bin))
      (refused contract csc->quantile-dmatrix ["#:max-bin"]
               (csc->quantile-dmatrix indptr-csc indices-csc entries-csc 100 #:max-bin max-bin))
      (refused contract columns->quantile-dmatrix ["#:max-bin"]
               (columns->quantile-dmatrix columns #:max-bin max-bin)))
    (refused contract quantile-dmatrix ["64 bins, but #:ref has 16"]
             (quantile-dmatrix rows-test #:max-bin 64 #:ref dtrain))
    (check-equal? (quantile-dmatrix-max-bin
                   (quantile-dmatrix rows-test #:max-bin 16 #:ref dtrain))
                  16)
    (for ([nthread (in-list '(0 -1 1.0))])
      (refused contract quantile-dmatrix ["#:nthread"] (quantile-dmatrix rows #:nthread nthread))))

  (test-case "#:ref is a quantile DMatrix"
    (refused contract quantile-dmatrix ["#:ref" "quantile-dmatrix?"]
             (quantile-dmatrix rows-test #:ref plain))
    (refused contract columns->quantile-dmatrix ["#:ref" "quantile-dmatrix?"]
             (columns->quantile-dmatrix columns #:ref plain)))

  (test-case "data that differs from #:ref in width, names or types is refused"
    (define two-columns (map (lambda (row) (take row 2)) rows))
    (define-values (starts places cells) (rows->csr two-columns))
    (refused contract quantile-dmatrix ["the data has 2 features, and #:ref has 4"]
             (quantile-dmatrix two-columns #:ref dtrain))
    (refused contract quantile-dmatrix ["the data has 2 features, and #:ref has 4"]
             (quantile-dmatrix (f32vector 1.0 2.0) #:ncol 2 #:ref dtrain))
    (refused contract csr->quantile-dmatrix ["the data has 2 features, and #:ref has 4"]
             (csr->quantile-dmatrix starts places cells 2 #:ref dtrain))
    (refused contract columns->quantile-dmatrix ["the data has 2 features, and #:ref has 4"]
             (columns->quantile-dmatrix (take columns 2) #:ref dtrain))
    (refused contract quantile-dmatrix ["x0" "(\"a\" \"b\" \"c\" \"d\")"]
             (quantile-dmatrix (rows->table rows '("a" "b" "c" "d")) #:ref named))
    (refused contract quantile-dmatrix ["(\"d\" \"c\" \"b\" \"a\")"]
             (quantile-dmatrix rows #:feature-names '("d" "c" "b" "a") #:ref named))
    (refused contract quantile-dmatrix ["#:feature-types" "(\"q\" \"q\" \"q\" \"q\")"]
             (quantile-dmatrix rows #:feature-types '("q" "q" "q" "q") #:ref typed))
    (refused contract quantile-dmatrix ["#:feature-types"]
             (quantile-dmatrix rows #:feature-types types #:ref dtrain)))

  (test-case "data that agrees with #:ref in another form is taken"
    (check-equal? (dmatrix-feature-names (quantile-dmatrix rows #:ref named))
                  (dmatrix-feature-names named))
    (check-equal? (dmatrix-feature-types (quantile-dmatrix rows #:feature-types types #:ref typed))
                  types)
    (check-pred quantile-dmatrix? (quantile-dmatrix (rows->table rows) #:ref dtrain))
    (check-pred quantile-dmatrix?
                (quantile-dmatrix (rows->dataframe rows) #:ref named))
    (define labeled
      (columns->table `(("x0" 1.0 2.0) ("y" 1.0 2.0) ("x1" 1.0 2.0) ("x2" 1.0 2.0) ("x3" 1.0 2.0))))
    (check-equal? (dmatrix-label (quantile-dmatrix labeled #:labels "y" #:ref named)) '(1.0 2.0)))

  (define categorical (quantile-dmatrix (columns->table toy) #:labels toy-labels #:categorical #t))
  (define toy-params '((min_child_weight . 0)))

  (test-case "#:ref has the categories"
    (refused contract quantile-dmatrix ["#:ref has the categories"]
             (quantile-dmatrix (columns->table toy) #:categorical #t #:ref categorical))
    (refused read quantile-dmatrix ["has no categories, but #:ref has" "color"]
             (quantile-dmatrix '((0.0 1.0)) #:ref categorical))
    (refused read columns->quantile-dmatrix ["has no categories, but #:ref has" "color"]
             (columns->quantile-dmatrix (list (f32vector 0.0) (f32vector 1.0)) #:ref categorical)))

  (test-case "a category that #:ref does not have is an error, or missing"
    (define unseen (columns->table '(("color" "green" "pink" +nan.0) ("size" 1.0 2.0 3.0))))
    (refused read quantile-dmatrix ["pink" "color"] (quantile-dmatrix unseen #:ref categorical))
    (define model (fit categorical #:params toy-params))
    (define bins (quantile-dmatrix unseen #:ref categorical #:unseen-category 'missing))
    (check-equal? (predict model bins)
                  (predict model unseen #:unseen-category 'missing)))

  ;; The bins of a categorical feature end at the last code of the rows that made them.
  ;; XGBoost would take a higher code for that one.
  (test-case "a code that the rows of #:ref do not have is an error"
    (define codes '((0.0) (1.0) (2.0) (1.0)))
    (define bins (quantile-dmatrix codes #:labels '(1 2 3 2) #:feature-types '("c")))
    (define known '((2.0) (0.0) (+nan.0)))
    (define unknown '((2.0) (0.0) (3.0)))
    (for ([make (in-list
                 (list (lambda (data) (quantile-dmatrix data #:ref bins))
                       (lambda (data)
                         (define-values (starts places cells) (rows->csr data))
                         (csr->quantile-dmatrix starts places cells 1 #:ref bins))
                       (lambda (data)
                         (define-values (starts places cells) (rows->csc data))
                         (csc->quantile-dmatrix starts places cells 3 #:ref bins))
                       (lambda (data)
                         (columns->quantile-dmatrix (rows->columns data) #:ref bins))))]
          [who (in-list '(quantile-dmatrix csr->quantile-dmatrix csc->quantile-dmatrix
                                           columns->quantile-dmatrix))])
      (check-equal? (dmatrix->list (make known)) known)
      (check-refused 'read who '("a category that the rows of #:ref do not have" "row: 2" "3")
                     (lambda () (make unknown)))))

  (test-case "a quantile DMatrix cannot be sliced, saved or cross-validated"
    (refused contract dmatrix-slice ["a quantile DMatrix has bins" "cannot be sliced"]
             (dmatrix-slice dtrain '(0 1)))
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "bins.buffer"))
       (refused contract dmatrix-save-binary! ["a quantile DMatrix has bins" "cannot be saved"]
                (dmatrix-save-binary! dtrain file))
       (check-false (file-exists? file))))
    (refused contract cv ["a quantile DMatrix has bins" "cannot be sliced"]
             (cv dtrain #:rounds 2 #:folds 2)))

  (define (booster-with params)
    (define b (booster))
    (for ([(key value) (in-dict (append params quiet))])
      (booster-set-param! b key value))
    b)

  (define ones (make-list 100 1.0))

  ;; Each way to train a round on `dtrain` is refused, and leaves the booster able to train
  ;; on the plain data as if nothing had happened.
  (define (check-no-round params patterns)
    (check-refused 'read 'train patterns (lambda () (fit dtrain #:params params)))
    (for ([round! (in-list (list (lambda (b) (booster-update-one-iter! b 0 dtrain))
                                 (lambda (b) (booster-train-one-iter! b 0 dtrain ones ones))))]
          [who (in-list '(booster-update-one-iter! booster-train-one-iter!))])
      (define refusing (booster-with params))
      (define fresh (booster-with params))
      (check-refused 'read who patterns (lambda () (round! refusing)))
      (for ([b (in-list (list refusing fresh))])
        (booster-update-one-iter! b 0 plain))
      (check-equal? (predict refusing plain) (predict fresh plain))))

  (test-case "only hist trains on bins"
    (define hist-only "a quantile DMatrix can train only with the tree method \"hist\"")
    (check-no-round '((tree_method . exact)) (list hist-only "tree method: \"exact\""))
    (check-no-round '((tree_method . approx)) (list hist-only "tree method: \"approx\""))
    (for ([updater (in-list '("grow_colmaker,prune" "grow_histmaker" "refresh"))]
          [method (in-list '("exact" "approx" "refresh"))])
      (check-refused 'read 'train (list hist-only method)
                     (lambda () (fit dtrain #:params `((updater . ,updater))))))
    ;; Its default updater, shotgun, gives other numbers each time.
    (check-no-round '((booster . gblinear) (updater . coord_descent))
                    '("the booster gblinear cannot train with a quantile DMatrix"))
    (for ([params (in-list '(((tree_method . hist)) ((tree_method . auto))
                             ((updater . "grow_quantile_histmaker"))))])
      (check-equal? (booster-dump (fit dtrain #:params (cons '(max_bin . 16) params)))
                    (booster-dump (fit plain #:params (cons '(max_bin . 16) params))))))

  (test-case "max_bin is that of the bins"
    (define patterns
      '("the bins of the data are not those of the parameter max_bin" "max_bin: 256"
        "#:max-bin of the data: 16"))
    (check-no-round '() patterns)
    (check-no-round '((max_bin . 64)) (list (first patterns) "64" "16"))
    (define from (fit plain #:params '((max_bin . 64))))
    (check-refused 'read 'train (list (first patterns) "64" "16")
                   (lambda () (train dtrain #:from from #:rounds 1)))
    (check-equal? (booster-boosted-rounds (fit dtrain #:from from)) 4))

  (test-case "sparse_threshold is the default"
    (check-no-round '((max_bin . 16) (sparse_threshold . 0.5))
                    '("sparse_threshold cannot change with a quantile DMatrix" "0.5"))
    (check-pred booster? (fit dtrain #:params '((max_bin . 16) (sparse_threshold . 0.2)))))

  (test-case "a callback cannot change the bins of the rounds after it"
    (define calls 0)
    (define (change! model _round _scores)
      (set! calls (add1 calls))
      (booster-set-param! model "max_bin" 64)
      #f)
    (refused read train ["the bins of the data are not those of the parameter max_bin"]
             (fit dtrain #:callbacks (list (training-callback #:after-iteration change!))))
    (check-equal? calls 1))

  (test-case "an evaluation set has the bins of the training matrix"
    (define patterns
      '("the evaluation set has bins of its own; make it with #:ref" "evaluation set: \"mine\""))
    (check-refused 'read 'train patterns
                   (lambda () (fit dtrain #:evals `(("mine" . ,other-bins)))))
    (check-refused 'read 'train patterns
                   (lambda () (fit plain #:evals `(("same" . ,plain) ("mine" . ,other-bins)))))
    (define expected (fit plain #:evals `(("valid" . ,(dmatrix rows-test #:labels ys-test)))))
    (for ([deval (in-list (list same-bins (dmatrix rows-test #:labels ys-test)))])
      (check-equal? (booster-eval-history (fit dtrain #:evals `(("valid" . ,deval))))
                    (booster-eval-history expected))))

  (test-case "a model that was trained on bins takes no other bins"
    (define model (fit dtrain))
    (define problem "the model was trained with other bins; give it a dmatrix")
    (define (check-other b)
      (define raw (predict b rows-test))
      (refused read predict [problem "inplace-predict"] (predict b other-bins))
      (refused read booster-eval-one-iter [problem]
               (booster-eval-one-iter b 0 (list (cons "eval" other-bins))))
      (refused read train [problem] (fit other-bins #:from b))
      (refused read booster-update-one-iter! [problem]
               (booster-update-one-iter! b 2 other-bins))
      (check-equal? (predict b same-bins) raw)
      (check-equal? (predict b (dmatrix rows-test)) raw))
    (check-other model)
    (check-other (booster-slice model 0 1)))

  (test-case "a model that was loaded is not checked"
    (define model (fit dtrain))
    (define loaded (bytes->booster (booster->bytes model)))
    (check-equal? (predict loaded same-bins) (predict model same-bins))
    (check-equal? (length (predict loaded other-bins)) 30))

  (test-case "a refused call leaves the matrices and the model usable"
    (define model (fit dtrain))
    (define before (list (dmatrix->list dtrain) (cut-of dtrain) (booster-dump model)))
    (for ([use (in-list (list (lambda () (dmatrix-slice dtrain '(0)))
                              (lambda () (predict model other-bins))
                              (lambda () (fit dtrain #:params '()))
                              (lambda () (fit dtrain #:evals `(("mine" . ,other-bins))))
                              (lambda () (quantile-dmatrix rows #:ref dtrain #:max-bin 8))
                              (lambda () (quantile-dmatrix rows #:ref dtrain #:labels '(1.0)))))])
      (check-exn exn:fail:contract? use))
    (check-equal? (list (dmatrix->list dtrain) (cut-of dtrain) (booster-dump model)) before)
    (check-equal? (booster-dump (fit dtrain)) (booster-dump model)))

  (test-case "the categorical features of a quantile DMatrix stay as they are"
    (for ([new-types (in-list '(("c" "q" "q" "c") ("q" "q" "q" "q")))])
      (refused read dmatrix-set-feature-types! ["quantile DMatrix"]
               (dmatrix-set-feature-types! typed new-types)))
    (check-equal? (dmatrix-feature-types typed) types)
    (dmatrix-set-feature-types! typed '("float" "int" "q" "c"))
    (check-equal? (dmatrix-feature-types typed) '("float" "int" "q" "c")))

  (test-case "metadata of another length is refused by the constructor"
    (refused contract quantile-dmatrix ["#:weights" "1 values for 100 rows"]
             (quantile-dmatrix rows #:weights '(1.0)))
    (refused contract quantile-dmatrix ["#:labels" "1 values for 100 rows"]
             (quantile-dmatrix rows #:labels '(1.0)))
    (refused contract columns->quantile-dmatrix ["#:group"]
             (columns->quantile-dmatrix columns #:group '(99))))

  (test-case "an infinite value is refused, and one row that has a column twice"
    (define infinite (list-set rows 7 '(1.0 +inf.0 1.0 1.0)))
    (refused read quantile-dmatrix ["row: 7"] (quantile-dmatrix infinite))
    (refused read columns->quantile-dmatrix ["row: 7"]
             (columns->quantile-dmatrix (rows->columns infinite)))
    (refused read csr->quantile-dmatrix ["row 1 has column 0 twice"]
             (csr->quantile-dmatrix (u64vector 0 1 3) (u32vector 0 0 0) (f32vector 1.0 2.0 3.0) 1))))
