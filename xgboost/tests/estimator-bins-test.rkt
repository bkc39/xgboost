#lang racket/base

;; A fit trains on a quantile DMatrix wherever that gives the model and the scores of the
;; values. One with `sparse_threshold` trains on the values.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict in-dict)
           (only-in racket/list append* make-list range)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           (only-in "categorical-table.rkt" columns->table toy toy-labels)
           (only-in "estimator-data.rkt" booster-of)
           (only-in "quantile-data.rkt" random-rows row->label))

  (define on-values '((sparse_threshold . 0.2)))

  (define X (random-rows 300 #:seed 1))
  (define X-test (random-rows 80 #:seed 2))
  (define numbers (map row->label X))
  (define numbers-test (map row->label X-test))
  (define row-weights
    (for/list ([i (in-range 300)]) (if (zero? (modulo i 7)) 0.0 (+ 0.5 (modulo i 4)))))

  ;; The matrix of the training, and then that of each evaluation set.
  (define (matrices result)
    (booster-cache (booster-of result)))

  (define (outcome-of-booster b)
    (list (booster-dump b #:format "json" #:with-stats? #t)
          (booster-eval-history b)
          (booster-best-iteration b)))

  (define (outcome result)
    (outcome-of-booster (booster-of result)))

  ;; fit: parameters -> a result. on-bins: whether each of its matrices is of bins.
  (define (check-as-on-values fit on-bins)
    (define result (fit '()))
    (define expected (fit on-values))
    (check-equal? (map quantile-dmatrix? (matrices result)) on-bins)
    (check-equal? (map quantile-dmatrix? (matrices expected)) (map (lambda (_) #f) on-bins))
    (check-equal? (outcome result) (outcome expected)))

  (define (fit-numbers rows y params
                       #:weights [weights #f]
                       #:evals [evals '()]
                       #:early-stopping-rounds [stopping #f]
                       #:missing [missing +nan.0])
    (xgb-regressor-fit rows y
                       #:n-estimators 12
                       #:params params
                       #:sample-weight weights
                       #:eval-set evals
                       #:missing missing
                       #:early-stopping-rounds stopping
                       #:verbose-eval #f))

  (define binned-params
    '(()
      ((max-bin . 16) (max_depth . 3))
      ((tree-method . hist) (booster . gbtree) (nthread . 1))
      ((tree_method . "auto") (n-jobs . -1))
      ((booster . "dart") (rate_drop . 0.5))
      ((subsample . 0.6) (colsample_bytree . 0.6) (seed . 3))
      ((grow_policy . lossguide) (max_leaves . 6) (lambda . 0) (min_child_weight . 0))
      ((objective . "reg:absoluteerror") (num_parallel_tree . 2))
      ((objective . "reg:quantileerror") (quantile_alpha . (0.2 0.8)))))

  (test-case "a fit on bins has the trees and the scores of one on values"
    (for* ([params (in-list binned-params)]
           [weights (in-list (list #f row-weights))])
      (with-check-info (['params params] ['weighted? (and weights #t)])
        (check-as-on-values
         (lambda (more)
           (fit-numbers X numbers (append more params)
                        #:weights weights
                        #:evals (list (cons X-test numbers-test))
                        #:early-stopping-rounds 3))
         '(#t #t)))))

  (test-case "what needs the values trains on them, and else is as before"
    (for ([params (in-list `(((tree_method . exact))
                             ((tree-method . "approx"))
                             ((updater . "grow_colmaker,prune"))
                             ((updater . "grow_quantile_histmaker"))
                             ((process_type . default))
                             ((max_bin . "16"))
                             ((booster . gblinear) (nthread . 1))
                             ,on-values))])
      (define fitted (fit-numbers X numbers params))
      (define trained
        (train (dmatrix X #:labels numbers) #:rounds 12 #:params (cons '(seed . 0) params)))
      (with-check-info (['params params])
        (check-equal? (map quantile-dmatrix? (matrices fitted)) '(#f))
        (check-equal? (outcome fitted) (outcome-of-booster trained)))))

  (test-case "a wrong max_bin is refused as before"
    (for ([(max-bin problem) (in-dict '((1 . "max_bin should be greater equal to 2")
                                        ("16.5" . "Invalid Parameter format for max_bin")
                                        (1e6 . "Invalid Parameter format for max_bin")))])
      (check-exn (regexp (string-append "^xgb-regressor-fit: .*" problem))
                 (lambda () (fit-numbers X numbers `((max_bin . ,max-bin)))))))

  (define (number->kind number)
    (cond
      [(< number 1) "a"]
      [(< number 2) "b"]
      [else "c"]))
  (define kinds (map number->kind numbers))
  (define kinds-test (map number->kind numbers-test))
  (define (number->grade number)
    (if (< number 1.5) 0 1))
  (define grades (map number->grade numbers))
  (define grades-test (map number->grade numbers-test))
  (define queries (make-list 30 10))
  (define queries-test '(40 0 40))
  (define query-weights (for/list ([i (in-range 30)]) (modulo i 3)))

  (define (fit-classes params)
    (xgb-classifier-fit X kinds
                        #:params params
                        #:sample-weight row-weights
                        #:eval-set (list (cons X-test kinds-test))
                        #:verbose-eval #f))

  (define (fit-ranker params)
    (xgb-ranker-fit X grades
                    #:group queries
                    #:sample-weight query-weights
                    #:params params
                    #:eval-set (list (cons X-test grades-test))
                    #:eval-group (list queries-test)))

  (define (fit-forest params)
    (xgb-rf-regressor-fit X numbers
                          #:params params
                          #:n-estimators 10
                          #:sample-weight row-weights
                          #:eval-set (list (cons X-test numbers-test))
                          #:verbose-eval #f))

  (define (fit-pairs params)
    (define (pairs labels) (map (lambda (label) (list label (- label))) labels))
    (fit-numbers X (pairs numbers) (cons '(multi_strategy . "multi_output_tree") params)
                 #:evals (list (cons X-test (pairs numbers-test)))))

  (define (fit-toy params)
    (define table (columns->table toy))
    (xgb-regressor-fit table toy-labels
                       #:categorical #t
                       #:params (append params '((min_child_weight . 0)))
                       #:eval-set (list (cons table (reverse toy-labels)))
                       #:verbose-eval #f))

  (test-case "so do all estimators, several labels and categories"
    (for ([fit (in-list (list fit-classes fit-ranker fit-forest fit-pairs fit-toy))])
      (with-check-info (['fit fit])
        (check-as-on-values fit '(#t #t)))))

  (define (check-training-data-as-copy fit-with)
    (define result (fit-with values))
    (define copied (fit-with (lambda (cells) (map values cells))))
    (define (own-matrix? fitted)
      (match-define (list dtrain dm) (matrices fitted))
      (not (eq? dtrain dm)))
    (check-false (own-matrix? result))
    (check-true (own-matrix? copied))
    (check-equal? (outcome result) (outcome copied)))

  (test-case "the training data as an evaluation set has the scores of a copy"
    (for ([params (in-list binned-params)])
      (with-check-info (['params params])
        (check-training-data-as-copy
         (lambda (copy) (fit-numbers X numbers params #:evals (list (cons (copy X) numbers)))))))
    (check-training-data-as-copy
     (lambda (copy)
       (xgb-classifier-fit X kinds
                           #:sample-weight row-weights
                           #:eval-set (list (cons X kinds))
                           #:sample-weight-eval-set (list (copy row-weights))
                           #:verbose-eval #f)))
    (check-training-data-as-copy
     (lambda (copy)
       (xgb-ranker-fit X grades
                       #:group queries
                       #:sample-weight query-weights
                       #:eval-set (list (cons X grades))
                       #:eval-group (list (copy queries))
                       #:sample-weight-eval-set (list query-weights)))))

  (test-case "the training rows with other weights are a set of their own"
    (check-as-on-values
     (lambda (params)
       (fit-numbers X numbers params #:weights row-weights #:evals (list (cons X numbers))))
     '(#t #t))
    (define weighted
      (fit-numbers X numbers '() #:weights row-weights #:evals (list (cons X numbers))))
    (match-define (list dtrain dm) (matrices weighted))
    (check-equal? (dmatrix-weight dtrain) row-weights)
    (check-equal? (dmatrix-weight dm) '()))

  ;; Rows with a value have the label 0, others 1: a tree can split only at the last edge of
  ;; the bins, above every value.
  (define seen-rows (append (make-list 8 '(1.0)) (make-list 8 '(+nan.0))))
  (define seen-labels (append (make-list 8 0) (make-list 8 1)))

  (test-case "an evaluation set with a value past the last bin is scored on its values"
    (check-as-on-values
     (lambda (params)
       (fit-numbers seen-rows seen-labels params
                    #:evals '((((1.5) (+nan.0)) . (0 1)) (((5.0) (+nan.0)) . (0 1)))))
     '(#t #t #f)))

  (test-case "so is one with an infinity, which a missing value of the other sign allows"
    (for ([infinity (in-list '(-inf.0 +inf.0))])
      (check-as-on-values
       (lambda (params)
         (fit-numbers '((1.0) (2.0) (3.0)) '(1 2 3) params
                      #:missing (- infinity)
                      #:evals `((((1.0) (,(- infinity))) . (1 2)) (((,infinity) (2.0)) . (1 2)))))
       '(#t #t #f))))

  (test-case "so is one with a category that the training rows do not have"
    (define (colors . names) (columns->table `(("color" ,@names))))
    (check-as-on-values
     (lambda (params)
       (xgb-regressor-fit (colors "blue" "red" "blue" "red") '(1 2 1 2)
                          #:categorical '(("color" "blue" "red" "pink"))
                          #:params (append params '((min_child_weight . 0)))
                          #:eval-set (list (cons (colors "red" "blue") '(1 2))
                                           (cons (colors "red" "pink") '(1 2)))
                          #:verbose-eval #f))
     '(#t #t #f)))

  (test-case "training rows past the last bin, which have no weight, are trained on as values"
    (define rows (cons '(5.0) seen-rows))
    (define labels (cons 0 seen-labels))
    (check-as-on-values
     (lambda (params)
       (fit-numbers rows labels params
                    #:weights (cons 0 (make-list 16 1))
                    #:evals (list (cons rows labels))))
     '(#f #f)))

  (test-case "as many queries as rows, some of them empty, are trained on as values"
    (check-as-on-values
     (lambda (params)
       (xgb-ranker-fit X grades
                       #:group (append* (make-list 150 '(0 2)))
                       #:sample-weight (range 300)
                       #:params (append params '((max_bin . 4)))))
     '(#f)))

  ;; XGBoost leaves the first row out of the bins, as it takes its weight to be 0, and its value
  ;; is past them. The score of its query is of the values, not of the bins of the training.
  (test-case "training data that is trained on as values is scored as a copy"
    (define rows (append* '((5.0) (+nan.0)) (make-list 7 '((1.0) (+nan.0)))))
    (define labels (append* (make-list 8 '(0 1))))
    (define sizes (append* (make-list 8 '(0 2))))
    (define weights (range 16))
    (define (fit eval-rows)
      (xgb-ranker-fit rows labels
                      #:group sizes
                      #:sample-weight weights
                      #:n-estimators 5
                      #:params '((min_child_weight . 0))
                      #:eval-set (list (cons eval-rows labels))
                      #:eval-group (list sizes)
                      #:sample-weight-eval-set (list weights)))
    (check-equal? (map quantile-dmatrix? (matrices (fit rows))) '(#f #f))
    (check-equal? (outcome (fit rows)) (outcome (fit (map values rows))))))
