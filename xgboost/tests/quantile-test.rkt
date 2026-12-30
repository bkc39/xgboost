#lang racket/base

;; Laws of the DMatrix of bins, whose model, predictions and scores are those of a plain one.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/list drop flatten last make-list range remove-duplicates shuffle take)
           (only-in racket/match match-define)
           (only-in racket/math nan?)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "categorical-table.rkt"
           "input-kinds.rkt"
           "python-fixture.rkt"
           "quantile-data.rkt")

  (define rows (random-rows 200 #:seed 1))
  (define ys (map row->label rows))
  (define rows-test (random-rows 60 #:seed 2))
  (define ys-test (map row->label rows-test))
  (define weights (for/list ([i (in-range 200)]) (+ 0.25 (modulo i 7))))

  (define (fit dm #:params [params '()] #:evals [evals '()] #:from [from #f] #:rounds [rounds 4])
    (train dm #:params (append params quiet) #:rounds rounds #:evals evals #:from from
           #:verbose-eval #f))

  (define (dump model)
    (booster-dump model #:with-stats? #t))

  (define (varied? model dm)
    (> (length (remove-duplicates (predict model dm))) 3))

  (define (metadata dm)
    (for/list ([get (in-list (list dmatrix-rows dmatrix-cols dmatrix-feature-names
                                   dmatrix-feature-types dmatrix-label dmatrix-weight
                                   dmatrix-base-margin dmatrix-group-ptr dmatrix-categories))])
      (get dm)))

  (test-case "every constructor gives the metadata of its plain sibling"
    (define sizes '(120 80))
    (for* ([m (in-list makers)]
           [options (in-list
                     `(()
                       ((#:labels . ,ys) (#:weights . ,weights) (#:base-margin . ,ys)
                                         (#:feature-types . ,types)
                                         (#:feature-names . ("a" "b" "c" "d")))
                       ((#:labels . ,(map list ys weights)) (#:base-margin . ,(map list ys ys))
                                                            (#:group . ,sizes))
                       ((#:labels . ,ys) (#:weights . (1.0 2.0))
                                         (#:qid . ,(append (make-list 120 1) (make-list 80 4))))))])
      (with-check-info (['input (maker-name m)] ['options (map car options)])
        (define quantile (apply make-quantile m rows options))
        (check-true (quantile-dmatrix? quantile))
        (check-equal? (metadata quantile) (metadata (apply make-plain m rows options))))))

  (test-case "text columns give the categories and the codes of a dmatrix"
    (for ([X (in-list (cons (columns->table toy)
                            (for/list ([dtype (in-list '(categorical enum))])
                              (columns->dataframe toy dtype))))])
      (define plain (dmatrix X #:labels toy-labels #:categorical #t))
      (define quantile (quantile-dmatrix X #:labels toy-labels #:categorical #t))
      (check-equal? (metadata quantile) (metadata plain))
      (check-equal? (map car (dmatrix->list quantile)) (map car (dmatrix->list plain)))
      (define params '((min_child_weight . 0)))
      (check-equal? (dump (fit quantile #:params params)) (dump (fit plain #:params params)))))

  (test-case "labels, weights and groups may be columns of a table"
    (define columns
      `(("x" ,@(map cadr rows)) ("y" ,@ys) ("w" ,@weights)))
    (define (check-named targets [row-weights #f])
      (define table (columns->table columns))
      (check-equal? (metadata (quantile-dmatrix table #:labels targets #:weights row-weights))
                    (metadata (dmatrix table #:labels targets #:weights row-weights))))
    (check-named "y" "w")
    (check-named '("y" "w")))

  (test-case "every constructor gives the same bins and the same model"
    (define-values (cuts dumps)
      (for/lists (_cuts _dumps) ([m (in-list makers)])
        (define dm (make-quantile m rows `(#:labels . ,ys) `(#:feature-types . ,types)
                                  '(#:feature-names . ("a" "b" "c" "d")) '(#:max-bin . 16)))
        (values (cut-of dm) (dump (fit dm #:params '((max_bin . 16)))))))
    (check-equal? (remove-duplicates cuts) (list (car cuts)))
    (check-equal? (remove-duplicates dumps) (list (car dumps))))

  (test-case "the number of threads does not change the bins"
    (define (cut nthread)
      (cut-of (quantile-dmatrix rows #:weights weights #:nthread nthread #:max-bin 16)))
    (for ([nthread (in-list (list 1 3 (expt 10 30)))])
      (check-equal? (cut nthread) (cut #f))))

  (define marked
    (for/list ([row (in-list rows)])
      (for/list ([cell (in-list row)]) (if (nan? cell) -1000.0 cell))))
  (define with-constant-and-empty
    (for/list ([y (in-list ys)]) (list 3.0 y +nan.0)))
  (define grades
    (for/list ([y (in-list ys)])
      (cond
        [(> y 1) 2]
        [(> y 0) 1]
        [else 0])))

  ;; Names, parameters, rows and the options of a DMatrix.
  (define labeled `((#:labels . ,ys) (#:feature-types . ,types)))
  (define problems
    `(("256 bins" () ,rows ,@labeled)
      ("64 bins" ((max_bin . 64)) ,rows ,@labeled)
      ("16 bins" ((max_bin . 16)) ,rows ,@labeled)
      ("2 bins" ((max_bin . 2)) ,rows ,@labeled)
      ("weights" ((max_bin . 16)) ,rows (#:weights . ,weights) ,@labeled)
      ("a missing marker" ((max_bin . 16)) ,marked (#:missing . -1000) ,@labeled)
      ("a margin" () ,rows (#:base-margin . ,weights) ,@labeled)
      ("dart" ((booster . dart) (rate_drop . 0.5) (max_bin . 16)) ,rows ,@labeled)
      ("ranking" ((objective . "rank:ndcg") (max_bin . 16))
                 ,rows
                 (#:labels . ,grades)
                 (#:group . ,(make-list 10 20))
                 (#:weights . ,(take weights 10)))
      ("two labels" ((multi_strategy . "multi_output_tree") (max_bin . 16))
                    ,rows
                    (#:labels . ,(map list ys weights)))
      ("constant and empty columns" () ,with-constant-and-empty (#:labels . ,ys))
      ("one label for all rows" () ,rows (#:labels . ,(make-list 200 2.0)))))

  (for ([problem (in-list problems)])
    (match-define (list* name params X options) problem)
    (define plain (call-with-options dmatrix (list X) options))
    (define max-bin `(#:max-bin . ,(dict-ref params 'max_bin 256)))
    (define quantile (call-with-options quantile-dmatrix (list X) (cons max-bin options)))
    (define model (fit quantile #:params params #:evals `(("train" . ,quantile))))
    (define expected (fit plain #:params params #:evals `(("train" . ,plain))))

    (test-case (format "~a: the model is that of a dmatrix" name)
      (check-equal? (dump model) (dump expected))
      (check-equal? (booster-eval-history model) (booster-eval-history expected))
      (unless (equal? name "one label for all rows")
        (check-true (varied? expected plain))))

    (test-case (format "~a: bins predict as their rows do" name)
      (define from-bins (every-prediction model quantile))
      (check-equal? from-bins (every-prediction model plain))
      (check-equal? from-bins (every-prediction expected plain))))

  (test-case "own objectives, one round at a time and continued training give the same models"
    (define plain (dmatrix rows #:labels ys))
    (define quantile (quantile-dmatrix rows #:labels ys))
    (define (gradients margins dm)
      (values (for/list ([p (in-list (f32vector->list margins))] [y (in-list (dmatrix-label dm))])
                (- p y))
              (make-list (length ys) 1.0)))
    (define (step-by-step dm)
      (define b (booster))
      (for ([(key value) (in-dict quiet)])
        (booster-set-param! b key value))
      (booster-update-one-iter! b 0 dm)
      (define-values (gradient hessian) (gradients (predict b dm #:as 'f32vector) dm))
      (booster-train-one-iter! b 1 dm gradient hessian)
      b)
    (for ([train-on (in-list
                     (list (lambda (dm)
                             (train dm #:params quiet #:rounds 3 #:objective-fn gradients))
                           step-by-step
                           (lambda (dm) (fit dm #:from (fit dm)))))])
      (check-equal? (dump (train-on quantile)) (dump (train-on plain)))))

  (define (check-ref m params . options)
    (define max-bin (dict-ref params 'max_bin 256))
    (define dtrain (apply make-quantile m rows `(#:labels . ,ys) `(#:max-bin . ,max-bin)
                          `(#:feature-types . ,types) options))
    (define deval (make-quantile m rows-test `(#:labels . ,ys-test) `(#:ref . ,dtrain)))
    (check-equal? (cut-of deval) (cut-of dtrain))
    (check-equal? (quantile-dmatrix-max-bin deval) max-bin)
    (check-equal? (dmatrix-feature-types deval) types)
    (define plain (apply make-plain m rows `(#:labels . ,ys) `(#:feature-types . ,types) options))
    (define plain-eval (make-plain m rows-test `(#:labels . ,ys-test) `(#:feature-types . ,types)))
    (define model (fit dtrain #:params params #:evals `(("eval" . ,deval))))
    (check-equal? (booster-eval-history model)
                  (booster-eval-history (fit plain #:params params
                                             #:evals `(("eval" . ,plain-eval)))))
    (check-equal? (every-prediction model deval) (every-prediction model plain-eval)))

  (test-case "an evaluation set made with #:ref has its bins, and scores as a dmatrix does"
    (for ([m (in-list makers)])
      (with-check-info (['input (maker-name m)])
        (check-ref m '((max_bin . 16)))
        (check-ref m '() `(#:weights . ,weights)))))

  (define (reverse-cells column)
    (match-define (cons name cells) column)
    (cons name (reverse cells)))

  (test-case "#:ref gives the categories, in its order, of the rows of a table"
    (define dtrain (quantile-dmatrix (columns->table toy) #:labels toy-labels #:categorical #t))
    (define reversed (map reverse-cells toy))
    (define deval (quantile-dmatrix (columns->table reversed) #:labels (reverse toy-labels)
                                    #:ref dtrain))
    (check-equal? (dmatrix-categories deval) (dmatrix-categories dtrain))
    (check-equal? (dmatrix->list deval) (reverse (dmatrix->list dtrain)))
    (define model (fit dtrain #:params '((min_child_weight . 0)) #:evals `(("eval" . ,deval))))
    (check-equal? (predict model deval) (predict model (columns->table reversed)))
    (check-equal? (predict model deval) (reverse (predict model dtrain))))

  ;; With fewer bins than values, XGBoost picks the cuts from a sketch that the order shapes.
  (test-case "the order of the rows does not matter where each value has its bin"
    (random-seed 5)
    (define order (shuffle (range (length rows))))
    (define (permuted xs)
      (define v (list->vector xs))
      (for/list ([i (in-list order)]) (vector-ref v i)))
    (define (predict-from X labels)
      (define dm (quantile-dmatrix X #:labels labels #:feature-types types))
      (predict (fit dm) dm))
    (check-false (python-difference "permuted"
                                    (permuted (predict-from rows ys))
                                    (predict-from (permuted rows) (permuted ys)))))

  ;; The edge that is not above `x`. The bin before the first cut has none, and gives the
  ;; largest number below the cut, also for an `x` below that.
  (define (lower-edge cuts x)
    (for/last ([edge (in-list cuts)] [next-edge (in-list (cdr cuts))] #:when (<= edge x))
      (if (rational? edge) edge (flsingle-before next-edge))))

  (define (flsingle-before x)
    (define bits (integer-bytes->integer (real->floating-point-bytes x 4) #f))
    (floating-point-bytes->real (integer->integer-bytes ((if (positive? x) sub1 add1) bits) 4 #f)))

  (define (cuts-by-feature dm)
    (match-define (list starts all) (cut-of dm))
    (for/list ([start (in-list starts)] [end (in-list (cdr starts))])
      (~> all (drop start) (take (- end start)))))

  (test-case "dmatrix->list gives the lower edge of each bin, NaN and the categories"
    (define plain (dmatrix rows))
    (define quantile (quantile-dmatrix rows #:max-bin 16 #:feature-types types))
    (define cuts (cuts-by-feature quantile))
    (for ([values (in-list (dmatrix->list plain))]
          [edges (in-list (dmatrix->list quantile))])
      (for ([x (in-list values)] [edge (in-list edges)] [cuts (in-list cuts)] [type (in-list types)])
        (cond
          [(nan? x) (check-true (nan? edge))]
          [(equal? type "c") (check-equal? edge x)]
          [else (check-equal? edge (lower-edge cuts x))]))))

  ;; Splits at the last edge tell the rows that have a value from those that do not.
  (test-case "a value from the last edge on scores as the values below it"
    (define (check-edge training targets below past #:weights [row-weights #f] #:edge edge)
      (define dtrain (quantile-dmatrix training #:labels targets #:weights row-weights))
      (define model (fit dtrain #:params '((min_child_weight . 0))))
      (check-= (~> dtrain cut-of cadr last) edge 1e-6)
      (define (scores data)
        (predict model (quantile-dmatrix data #:ref dtrain)))
      (check-equal? (scores (list below)) (predict model (dmatrix (list below))))
      (check-equal? (scores (list past)) (scores (list below)))
      (check-not-equal? (scores (list past)) (predict model (dmatrix (list past)))))
    (define (or-missing x)
      (for/list ([i (in-range 40)]) (list (if (even? i) x +nan.0))))
    (define alternating (for/list ([i (in-range 40)]) (if (even? i) 0.0 5.0)))
    (check-edge (or-missing 0.0) alternating '(0.000005) '(0.01) #:edge 0.00001)
    (check-edge (or-missing -5.0) alternating '(-0.01) '(0.01) #:edge 0.00001)
    (check-edge (or-missing 3.0) alternating '(5.9) '(6.1) #:edge 6.00001)
    ;; A row of weight 0 is not among those that the edges are made from.
    (check-edge (cons '(7.0) (or-missing 3.0)) (cons 0.0 alternating) '(5.9) '(7.0)
                #:weights (cons 0.0 (make-list 40 1.0)) #:edge 6.00001))

  (test-case "matrices without rows work"
    (define dtrain (quantile-dmatrix rows #:labels ys #:feature-types types))
    (define model (fit dtrain))
    (define-values (indptr indices entries) (rows->csr '()))
    (for ([make (in-list (list (lambda (ref) (quantile-dmatrix (f32vector) #:ncol 4 #:ref ref))
                               (lambda (ref)
                                 (csr->quantile-dmatrix indptr indices entries 4 #:ref ref))
                               (lambda (ref)
                                 (columns->quantile-dmatrix (make-list 4 (f32vector)) #:ref ref))))])
      (check-equal? (dmatrix-rows (make #f)) 0)
      (check-equal? (dmatrix-cols (make #f)) 4)
      (define empty-eval (make dtrain))
      (check-equal? (cut-of empty-eval) (cut-of dtrain))
      (check-equal? (predict model empty-eval) '())))

  (test-case "weights that are set later do not change the bins"
    (define dm (quantile-dmatrix rows #:labels ys #:max-bin 16))
    (define cut (cut-of dm))
    (dmatrix-set-weight! dm weights)
    (check-equal? (dmatrix-weight dm) weights)
    (fit dm #:params '((max_bin . 16)))
    (check-equal? (cut-of dm) cut)
    (check-not-equal? (cut-of (quantile-dmatrix rows #:weights weights #:max-bin 16)) cut))

  (test-case "the setters work as on a dmatrix"
    (define (changed make)
      (define dm (make rows))
      (dmatrix-set-label! dm ys)
      (dmatrix-set-base-margin! dm weights)
      (dmatrix-set-feature-names! dm '("a" "b" "c" "d"))
      (dmatrix-set-feature-types! dm '("int" "q" "float" "q"))
      dm)
    (define quantile (changed quantile-dmatrix))
    (check-equal? (metadata quantile) (metadata (changed dmatrix)))
    (check-equal? (dump (fit quantile)) (dump (fit (changed dmatrix)))))

  (test-case "a matrix made with #:ref does not keep the training matrix"
    (define-values (deval training)
      (let ([dtrain (quantile-dmatrix rows #:labels ys)])
        (values (quantile-dmatrix rows-test #:labels ys-test #:ref dtrain)
                (make-weak-box dtrain))))
    (define cut (cut-of deval))
    (for ([_ (in-range 3)])
      (collect-garbage))
    (check-false (weak-box-value training))
    (check-equal? (cut-of deval) cut)
    (define again (quantile-dmatrix rows-test #:labels ys-test #:ref deval))
    (check-equal? (cut-of again) cut)
    (check-equal? (dump (fit deval #:evals `(("eval" . ,again)))) (dump (fit deval)))))
