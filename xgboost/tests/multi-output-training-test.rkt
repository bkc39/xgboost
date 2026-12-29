#lang racket/base

;; Training on several labels for each row. `python-test.rkt` has the predictions, scores,
;; early stopping and cross-validation of the same data.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/list first flatten make-list range second)
           rackunit
           "../main.rkt"
           "fixtures.rkt"
           "input-kinds.rkt"
           "python-fixture.rkt"
           "refusal.rkt")

  (define rows
    (for/list ([i (in-range 24)])
      (for/list ([j (in-range 4)]) (exact->inexact (modulo (* (+ i 1) (+ (* 2 j) 3)) 11)))))

  (define (labels-of k)
    (for/list ([i (in-range 24)])
      (for/list ([j (in-range k)]) (exact->inexact (modulo (* (+ i j) (+ i 2)) 7)))))

  (define (data k)
    (dmatrix rows #:labels (labels-of k)))

  (define two (data 2))
  (define quiet '((verbosity . 0) (min_child_weight . 0)))
  (define one-tree (cons '(multi_strategy . "multi_output_tree") quiet))

  (define (fit dm #:rounds [rounds 3] #:params [params quiet] #:from [from #f])
    (train dm #:rounds rounds #:params params #:from from))

  (define (shape-of output b)
    (predictions-shape (predict b two #:output output #:as 'predictions)))

  (test-case "predictions have a value for each label"
    (for ([params (in-list (list quiet one-tree))])
      (define b (fit two #:params params))
      (for ([(output shape) (in-hash (hash 'value '(24 2)
                                           'margin '(24 2)
                                           'contribs '(24 2 5)
                                           'interactions '(24 2 5 5)))])
        (check-equal? (shape-of output b) shape (format "~a" output)))
      (define by-row (predict b two))
      (check-equal? (map length by-row) (make-list 24 2))
      (check-equal? (inplace-predict b rows) by-row)))

  (test-case "a round has a tree for each label, or one for all"
    (check-equal? (length (booster-dump (fit two))) 6)
    (check-equal? (length (booster-dump (fit two #:params one-tree))) 3))

  (test-case "with a tree for each target, a target is learnt as if it were alone"
    (define fixture (read-fixture "two-targets"))
    (define X (fixture-ref fixture 'train 'rows))
    (define targets (fixture-ref fixture 'train 'labels))
    (for ([weights (in-list (list #f (fixture-weights fixture 'train)))])
      (define (predictions-from labels)
        (define dm (dmatrix X #:labels labels #:weights weights))
        (predict (train dm #:params (fixture-params fixture) #:rounds 12)
                 (fixture-ref fixture 'eval 'rows)))
      (define together (predictions-from targets))
      (for ([target (in-list (list first second))])
        (check-false (python-difference "alone"
                                        (predictions-from (map target targets))
                                        (map target together))))))

  (define (squared-error predictions dm)
    (values (map - (f32vector->list predictions) (flatten (dmatrix-label dm)))
            (make-list (f32vector-length predictions) 1)))

  (test-case "the gradients of squared error, given row by row, train the same model"
    (for ([params (in-list (list quiet one-tree))])
      (define from-half (cons '(base_score . 0.5) params))
      (define own (train two #:rounds 5 #:params from-half #:objective-fn squared-error))
      (check-equal? (predict own two) (predict (fit two #:rounds 5 #:params from-half) two))))

  (test-case "a custom objective and metric get the numbers of the labels in their order"
    (define seen '())
    (define (note! who predictions dm)
      (set! seen (cons (list who (f32vector->list predictions)) seen))
      (check-equal? (f32vector-length predictions) (length (flatten (dmatrix-label dm)))))
    (define b
      (train two #:rounds 1 #:params quiet #:evals (list (cons "same" two)) #:verbose-eval #f
             #:objective-fn (lambda (margins dm)
                              (note! 'objective margins dm)
                              (squared-error margins dm))
             #:metric-fn (lambda (predictions dm)
                           (note! 'metric predictions dm)
                           (cons "first" (f32vector-ref predictions 0)))))
    (check-equal? (map first seen) '(metric objective))
    (check-equal? (second (first seen)) (flatten (predict b two #:output 'margin)))
    (for ([n (in-list '(24 47 49))])
      (refused read train ("the gradient does not have one value for each row and output")
               (train two #:rounds 1 #:params quiet
                      #:objective-fn (lambda (_margins _dm)
                                       (values (make-list n 1) (make-list n 1)))))))

  (test-case "stratified folds need one label for each row"
    (refused read cv
             ("#:stratified? needs one label for each row" "labels for each row: 2" "rows: 24")
             (cv two #:stratified? #t #:params quiet))
    (check-equal? (length (cv-result-folds (cv two #:params quiet #:rounds 1))) 3))

  (test-case "an evaluation set has as many labels for each row as the training data"
    (define unscored (cons '(disable_default_eval_metric . 1) quiet))
    (define (train-with X set #:metric-fn [metric-fn #f] . more)
      (keyword-apply train
                     '(#:evals #:metric-fn #:params #:verbose-eval)
                     (list (list (cons "same" two) (cons "valid" set))
                           metric-fn
                           (if metric-fn unscored quiet)
                           #f)
                     (list X)
                     #:rounds 1
                     #:labels (and (pair? more) (first more))))
    (define (metric _predictions _dm)
      '("zero" . 0))
    (define (problem own trained)
      (format "evaluation set \"valid\" has ~a for each row, the training data ~a" own trained))
    (for ([metric-fn (in-list (list #f metric))])
      (refused contract train ("the #:evals argument of" (problem "1 label" 2))
               (train-with two (data 1) #:metric-fn metric-fn))
      (refused contract train ((problem "3 labels" 2))
               (train-with two (data 3) #:metric-fn metric-fn)))
    (define table (rows->table (map append rows (labels-of 2)) '("a" "b" "c" "d" "y" "z")))
    (define label-frame (rows->dataframe (labels-of 2)))
    (for ([X (in-list (list rows table rows))]
          [labels (in-list (list (labels-of 2) '("y" "z") label-frame))])
      (refused contract train ((problem "1 label" 2)) (train-with X (data 1) labels)))
    (define (train-on-one set)
      (train rows #:labels (map first (labels-of 1)) #:params quiet
             #:evals (list (cons "valid" set))))
    (refused contract train ((problem "2 labels" 1)) (train-on-one two))
    (check-pred booster? (train-with two (dmatrix rows) #:metric-fn metric))
    (define none (dmatrix (f32vector) #:ncol 4 #:labels '()))
    (check-pred booster? (train-with two none #:metric-fn metric)))

  ;; XGBoost would read past the end of the predictions with "ams@0.5" and "cox-nloglik", and
  ;; end the process with "mphe".
  (test-case "a scored set has a label for each row, or as many as the model has outputs"
    (define metrics (list "mphe" "ams@0.5" "cox-nloglik" "rmse"))
    (define (problem labels outputs)
      (format "evals has ~a labels for each row, the model ~a" labels outputs))
    (define (score b set)
      (booster-eval-one-iter b 1 (list (cons "same" (data 2)) (cons "valid" set))))
    (for* ([metric (in-list metrics)]
           [rounds (in-list '(0 1))]
           [params (in-list (list quiet one-tree))])
      (define b (fit two #:rounds rounds #:params (cons (cons 'eval_metric metric) params)))
      (refused read booster-eval-one-iter ((problem 3 "2 outputs") "evaluation set: \"valid\"")
               (score b (data 3)))
      (check-pred string? (score b (data 2))))
    (define of-one (fit (data 1) #:params (cons '(eval_metric . "mphe") quiet)))
    (refused read booster-eval-one-iter ((problem 2 "1 output"))
             (booster-eval-one-iter of-one 1 (list (cons "valid" two))))
    (define set (data 2))
    (check-exn #rx"^train: .*Inconsistent labels"
               (lambda ()
                 (train two #:rounds 2 #:params quiet #:eval-metric "mphe" #:verbose-eval #f
                        #:evals (list (cons "valid" set))
                        #:objective-fn (lambda (margins dm)
                                         (dmatrix-set-label! set (labels-of 3))
                                         (squared-error margins dm))))))

  (test-case "training goes on with as many labels as the model has outputs"
    (define (continue labels outputs)
      (fit (data labels) #:from (fit (data outputs))))
    (refused read train (#rx"^train: #:labels has 2 labels for each row, the model 1 output$")
             (continue 2 1))
    (refused read train (#rx"^train: #:labels has 3 labels for each row, the model 2 outputs$")
             (continue 3 2))
    (check-exn #rx"^train: .*Invalid shape of labels" (lambda () (continue 1 2)))
    (check-equal? (booster-boosted-rounds (continue 2 2)) 6)
    (check-equal? (shape-of 'value (fit two #:from (booster))) '(24 2))
    (define quantiles
      (append '((objective . "reg:quantileerror") (quantile_alpha . "[0.2, 0.8]")) quiet))
    (define of-quantiles (fit (data 1) #:params quantiles))
    (check-equal? (booster-boosted-rounds (fit (data 1) #:params quantiles #:from of-quantiles)) 6))

  (test-case "a model whose trees have several outputs is saved, and goes on"
    (define b (fit two #:params one-tree))
    (define bytes (booster->model-bytes b))
    (define expected (predict b two))
    (define (trees from params)
      (length (booster-dump (fit two #:rounds 2 #:params params #:from from))))
    (call-with-temporary-directory
     (lambda (dir)
       (for ([name (in-list '("model.json" "model.ubj"))])
         (define file (build-path dir name))
         (save-model b file)
         (check-equal? (predict (load-model file) two) expected))))
    (check-equal? (predict (model-bytes->booster bytes) two) expected)
    (check-equal? (trees b quiet) 5)
    (check-equal? (trees bytes one-tree) 5)
    (check-equal? (trees bytes quiet) 7))

  (test-case "an objective for one label refuses two, in the name of the caller"
    (define zeros-and-ones
      (dmatrix rows #:labels (for/list ([i (in-range 24)]) (list (modulo i 2) (modulo (add1 i) 2)))))
    (for ([objective+params (in-list '(("reg:quantileerror" (quantile_alpha . 0.5))
                                       ("reg:expectileerror" (expectile_alpha . 0.5))
                                       ("reg:normal")
                                       ("multi:softprob" (num_class . 2))
                                       ("multi:softmax" (num_class . 2))
                                       ("survival:cox")
                                       ("rank:ndcg")
                                       ("rank:pairwise")))])
      (define params (append (cdr objective+params) quiet))
      (define objective (car objective+params))
      (with-check-info (['objective objective])
        (check-exn #rx"^train: "
                   (lambda () (train zeros-and-ones #:objective objective #:params params)))
        (check-exn #rx"^cv: "
                   (lambda ()
                     (cv zeros-and-ones #:objective objective #:params params #:rounds 1)))))))
