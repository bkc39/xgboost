#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict dict-keys dict-ref in-dict)
           (only-in racket/list append-map filter-map flatten)
           (only-in racket/match match match-define match-lambda)
           (only-in racket/string string-prefix?)
           rackunit
           (only-in threading ~>)
           "../scribblings/utils.rkt"
           "chapter.rkt")

  (define page (chapter-body "changes"))

  (define renamed
    (~> (for/or ([part (in-list page)])
          (match part
            [`(tabular ,_ ... (list . ,rows)) rows] ;; noqa
            [_ #f]))
        (filter-map (match-lambda
                      [`(list (racketidfont ,old) (racket ,new)) (cons (string->symbol old) new)]
                      [_ #f])
                    _)))

  (define-values (variables syntaxes)
    (begin
      (dynamic-require 'xgboost (void))
      (module->exports 'xgboost)))
  (define exported (~> (append variables syntaxes) (append-map cdr _) (map car _)))

  ;; Programs of 0.3, which need only the new names, and their results.
  (define programs
    '([(dmatrix->list (make-dmatrix rows)) rows]
      [(dmatrix->list (make-dmatrix-from-csr (u64vector 0 2 4)
                                             (u32vector 0 1 0 1)
                                             (f32vector 1.0 5.0 2.0 3.0)
                                             2))
       '((1.0 5.0) (2.0 3.0))]
      [(dmatrix->list (make-dmatrix-from-csc (u64vector 0 2 4)
                                             (u32vector 0 1 0 1)
                                             (f32vector 1.0 2.0 5.0 3.0)
                                             2))
       '((1.0 5.0) (2.0 3.0))]
      [(dmatrix->list (make-dmatrix-from-columnar (list (f32vector 1.0 2.0) (f32vector 5.0 3.0))))
       '((1.0 5.0) (2.0 3.0))]
      [(dmatrix-label (make-dmatrix-from-uri "days.txt?format=libsvm")) '(1.0 0.0)]
      [(dmatrix->list (dataframe->dmatrix (dataframe (list (series '(1.0 2.0) #:name "a")))))
       '((1.0) (2.0))]
      [(let ([b (make-booster)])
         (booster-set-param! b "max_depth" 1)
         (booster? b))
       #t]
      [(predict-from-dense model rows) (predict model data)]
      [(predict-from-csr model (u64vector 0 2) (u32vector 0 1) (f32vector 1.0 5.0) 2)
       (list (car (predict model data)))]
      [(predict-from-columnar model (list (f32vector 1.0) (f32vector 5.0)))
       (list (car (predict model data)))]
      [(predict (load-model-from-bytes (save-model-to-bytes model)) data) (predict model data)]
      [(regexp-match? #rx"^\\[7\\]\ttrain-rmse:[0-9.]+$"
                      (eval-one-iter model 7 (list (cons "train" data))))
       #t]
      [(regexp-match? #rx"\"verbosity\"" (xgboost-get-global-config)) #t]))

  (define (with-new-names form)
    (match form
      [(cons first rest) (cons (with-new-names first) (with-new-names rest))]
      [_ (dict-ref renamed form form)]))

  (define (prepare ev)
    (for ([form (in-list '((require ffi/vector (only-in polars dataframe series) xgboost)
                           (xgboost-set-global-config! "{\"verbosity\": 0}")
                           (define rows '((1.0 5.0) (2.0 3.0) (3.0 4.0) (4.0 1.0)))
                           (define data (dmatrix rows #:labels '(1 2 3 5)))
                           (define model (train data #:rounds 3)) ;; noqa
                           (with-output-to-file "days.txt"
                             (lambda () (display "1 0:7\n0 0:8\n")))))])
      (ev form)))

  (test-case "each new name does what the old one did"
    (for ([(old new) (in-dict renamed)])
      (check-false (memq old exported) (symbol->string old))
      (check-not-false (memq new exported) (symbol->string new))
      (check-not-false (memq old (flatten programs)) (symbol->string old)))
    (call-with-xgboost-eval
     (lambda (ev)
       (prepare ev)
       (for ([program (in-list programs)])
         (match-define (list old-form result) program)
         (define form (with-new-names old-form))
         (check-not-equal? form old-form)
         (check-equal? (ev form) (ev result) (format "~s" form))))))

  (define (item-with text)
    (for*/or ([part (in-list page)]
              #:when (match part
                       [(cons 'itemlist _) #t]
                       [_ #f])
              [item (in-list (cdr part))])
      (and (pair? item) (member text item) item)))

  (test-case "the arguments that replace old ones"
    (call-with-xgboost-eval
     (lambda (ev)
       (prepare ev)
       (match-define `(item (racket #:iteration-end n) " is " (racket . ,range) ".")
         (item-with '(racket #:iteration-end n)))
       (check-equal? (ev `(let ([n 2]) (predict model data ,@range))) ;; noqa
                     (ev '(predict (booster-slice model 0 2) data)))
       (define two-targets
         (item-with '(racket (dmatrix-set-label! dm '((1.0 2.0) (3.0 4.0))))))
       (ev '(define dm (dmatrix '((1.0) (2.0)))))
       (match-define `(item ,_ ... (racket ,set-two-labels) . ,_) two-targets)
       (ev set-two-labels)
       (check-equal? (ev '(map length (predict (train dm) dm))) '(2 2)))))

  (define errors
    '([(dmatrix-set-label! data '(1 2 3 4 5 6 7 8)) #rx"8 values for 4 rows"]
      [(let ([other (dmatrix rows #:labels '(1 2 3 5) #:feature-names '("b" "a"))])
         (train named #:evals (list (cons "other" other))))
       #rx"does not have the model's feature names"]
      [(booster-update-one-iter! (train named)
                                 0
                                 (dmatrix rows #:labels '(1 2 3 5) #:feature-names '("b" "a")))
       #rx"does not have the model's feature names"]
      [(dmatrix-set-feature-names! data '("a [x]" "b")) #rx"has a \\[, \\] or <"]
      [(dmatrix (dataframe (list (series '(1.0 2.0) #:name "price [usd]"))))
       #rx"has a \\[, \\] or <"]
      [(dmatrix-set-feature-names! data '("a" "a")) #rx"\"a\" is there twice"]
      [(booster-set-feature-names! model '("a" "a")) #rx"\"a\" is there twice"]
      [(train data #:evals (list (cons "a" data) (cons "a" data))) #rx"\"a\" is there twice"]
      [(dmatrix-set-label! data '()) #rx"0 values for 4 rows"]
      [(dmatrix-set-weight! data '()) #rx"0 values for 4 rows"]
      [(dmatrix-set-group! data '()) #rx"sum to 0, but there are 4 rows"]
      [(dmatrix table #:labels "a" #:columns '("a" "b")) #rx"has \"a\", the column of #:labels"]
      [(dmatrix rows #:ncol 2) #rx"X is not a flat vector"]
      [(save-model model (format "file://~amodel.ubj" (current-directory)))
       #rx"unknown filesystem protocol"]))

  (test-case "calls that are errors now"
    (call-with-xgboost-eval
     (lambda (ev)
       (prepare ev)
       (ev '(define named (dmatrix rows #:labels '(1 2 3 5) #:feature-names '("a" "b"))))
       (ev '(define table (dataframe (list (series '(1.0 2.0) #:name "a") ;; noqa
                                           (series '(1.0 2.0) #:name "b")))))
       (for ([entry (in-list errors)])
         (match-define (list form message) entry)
         (check-exn message (lambda () (ev form)) (format "~s" form)))
       (check-equal? (ev '(predict (train named) (dmatrix rows #:feature-names '("b" "a"))
                                   #:validate-features? #f))
                     (ev '(predict (train named) rows))))))

  (define errors-since-0.4
    '([(booster-eval-one-iter (booster) 0 (list (cons "a" data))) #rx"the model is not trained"]
      [(save-model (booster) "model.ubj") #rx"the model is not trained"]
      [(booster->model-bytes (booster)) #rx"the model is not trained"]
      [(train (dmatrix rows)) #rx"the objective needs labels"]
      [(train data #:evals (list (cons "narrow" (dmatrix '((1.0)) #:labels '(1.0)))))
       #rx"the model's number of features"]
      [(train data #:objective-fn (lambda (_margins _dm) (values '(1.0) '(1.0))))
       #rx"one value for each row and output"]
      [(dmatrix-slice short-bounds '(0)) #rx"one bound for each row"]
      [(cv short-bounds #:folds 2) #rx"cv: there is not one bound for each row"]
      [(booster-set-feature-types! model '("float" "number")) #rx"contract violation"]
      [(booster-dump model #:feature-names '("a\0" "b") #:feature-types '("q" "q")) #rx"NUL"]
      [(model-bytes->booster (subbytes (booster->model-bytes model) 0 100)) #rx"damaged or cut off"]
      [(booster-set-param! (train data #:rounds 0) 'objective "multi:softprob") #rx"num_class"]
      [(booster-set-param! (train data #:rounds 0) 'objective "reg:quantileerror") #rx"quantile_alpha"]
      [(booster-set-param! model 'expectile_alpha #(0.1 0.9)) #rx"param-value/c"]
      [(booster-set-param! model 'expectile_alpha '(0.5)) #rx"param-value/c"]
      [(booster-set-param! model 'num_class 2) #rx"another number of outputs"]
      [(booster-set-config! model (booster-config (train data #:objective "reg:normal")))
       #rx"another objective than the model"]
      [(booster-set-param! model 'eta +inf.0) #rx"param-value/c"]
      [(booster-set-param! model 'eta "inf") #rx"param-value/c"]
      [(booster-set-param! model 'gamma "nan") #rx"param-value/c"]
      [(booster-set-param! (booster) 'num_trees 3) #rx"num_parallel_tree"]
      [(train data #:params '((booster . "gblinear") (lambda . +inf.0) (verbosity . 0)))
       #rx"infinite lambda"]
      [(train bounded #:objective "survival:aft" #:params '((base_score . 0)))
       #rx"which must be above 0"]
      [(train by-query #:objective "multi:softprob" #:num-class 3)
       #rx"the objective takes a weight for each row"]
      [(let ([ranked (dmatrix rows #:labels '(1 2 0 1) #:group '(2 2))])
         (define ranker (train ranked #:objective "rank:ndcg" #:evals (list (cons "a" ranked))))
         (dmatrix-set-group! ranked '(4))
         (booster-eval-one-iter ranker 0 (list (cons "a" ranked))))
       #rx"has other queries or labels"]
      [(let ([ranker (train (dmatrix (take rows 2) #:labels '(1 0) #:group '(2))
                            #:objective "rank:ndcg"
                            #:params '((lambdarank_unbiased . 1)))])
         (booster-update-one-iter! ranker 1 (dmatrix rows #:labels '(1 2 0 1) #:group '(2 2))))
       #rx"has more rows"]
      [(xgb-regressor-fit rows '(1.0 2.0) #:learning-rate +inf.0) #rx"contract violation"]
      [(train data
              #:from (train data
                            #:objective "reg:quantileerror"
                            #:params '((quantile_alpha 0.1 0.9)))
              #:params '((quantile_alpha 0.1 0.5 0.9)))
       #rx"another number of outputs"]
      [(train data #:evals (list (cons "two" (dmatrix rows #:labels rows))))
       #rx"has 2 labels for each row, the training data 1"]
      [(train data
              #:objective "reg:quantileerror"
              #:params '((quantile_alpha . "[0.2, 0.8]"))
              #:eval-metric "mphe"
              #:evals (list (cons "same" data)))
       #rx"has 1 label for each row, the model 2 outputs, and the metric mphe"]
      [(predict model data #:output 'approx-interactions) #rx"predict: contract violation"]))

  (test-case "a matrix of a fit has bins in place of the values"
    (call-with-xgboost-eval
     (lambda (ev)
       (prepare ev)
       (ev '(define fit (xgb-regressor-fit rows '(1 2 3 5))))
       (ev '(define fitted (car (booster-cache (xgb-regressor-result-booster fit)))))
       (check-equal? (ev '(dmatrix->list fitted)) (ev '(dmatrix->list (quantile-dmatrix rows))))
       (check-not-equal? (ev '(dmatrix->list fitted)) (ev 'rows))
       (check-exn #rx"bins in place of its values, and cannot be sliced"
                  (lambda () (ev '(dmatrix-slice fitted '(0))))))))

  (test-case "calls that are errors since 0.4, and what works instead"
    (call-with-xgboost-eval
     (lambda (ev)
       (prepare ev)
       (ev '(require (only-in racket/list take) (only-in xgboost/foreign dmatrix-set-float-info!)))
       (ev '(define by-query ;; noqa
              (dmatrix rows #:labels '(0 1 2 1) #:group '(2 2) #:weights '(1 2))))
       (ev '(define bounded (dmatrix rows)))
       (ev '(dmatrix-set-label-lower-bound! bounded '(1 2 3 4)))
       (ev '(dmatrix-set-label-upper-bound! bounded '(1 2 3 4)))
       (ev '(define short-bounds (dmatrix rows #:labels '(1 2 3 5))))
       (ev '(dmatrix-set-float-info! short-bounds "label_lower_bound" (f32vector 1.0 2.0)))
       (for ([entry (in-list errors-since-0.4)])
         (match-define (list form message) entry)
         (check-exn message (lambda () (ev form)) (format "~s" form)))
       (ev '(define higher (train data #:params '((base_score . 1)))))
       (ev '(predict higher data))
       (ev '(booster-set-param! higher 'base_score 5))
       (check-equal? (ev '(predict higher data)) (ev '(predict higher (dmatrix rows))))
       (ev '(define classes (dmatrix rows #:labels '(0 1 2 1))))
       (ev '(define (train-classes rounds)
              (train classes #:rounds rounds #:objective "multi:softprob" #:num-class 3)))
       (ev '(define (set-softprob! b)
              (booster-set-param! b 'num_class 3)
              (booster-set-param! b 'objective "multi:softprob")
              b))
       (ev '(define (after-a-round b)
              (booster-update-one-iter! b 0 classes)
              (predict b classes)))
       (define at-once (ev '(predict (train-classes 1) classes)))
       (check-equal? (map length at-once) '(3 3 3 3))
       (check-equal? (ev '(after-a-round (train-classes 0))) at-once)
       (check-equal? (ev '(after-a-round (set-softprob! (booster)))) at-once)
       (check-not-equal? (ev '(after-a-round (set-softprob! (train classes #:rounds 0)))) at-once)
       (ev '(define numbers (dmatrix rows #:labels '(1 5 0 9))))
       (check-exn #rx"base_score must be in \\(0,1\\)"
                  (lambda ()
                    (ev '(let ([b (train numbers #:rounds 0)])
                           (booster-set-param! b 'objective "binary:logistic")
                           (booster-update-one-iter! b 0 numbers)))))))))
