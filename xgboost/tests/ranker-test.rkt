#lang racket/base

;; The ranker: it gives the results of Python's XGBRanker, and what it does with queries.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict in-dict keyword-apply/dict)
           (only-in racket/list add-between append* make-list rest take)
           (only-in racket/match match-define)
           (only-in racket/math exact-floor)
           (only-in racket/port with-output-to-string)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           (only-in "categorical-table.rkt" columns->dataframe columns->table toy toy-labels)
           "estimator-data.rkt"
           "estimator-fixtures.rkt"
           "refusal.rkt")

  (check-estimator-fixtures "XGBRanker")
  (check-defaults 'ranker "XGBRanker" #:queries '((#:group . (3 3))))

  (define (sizes->ids sizes)
    (append* (for/list ([size (in-list sizes)] [i (in-naturals)])
               (make-list size (* 3 i)))))

  ;; The queries of the 90 rows of X, and of the 40 of X-test.
  (define sizes '(10 1 25 14 30 10))
  (define sizes-test '(15 5 20))
  (define ids (sizes->ids sizes))
  (define ids-test (sizes->ids sizes-test))

  (define (number->grade number)
    (~> number exact-floor (max 0) (min 3)))
  (define grades (map number->grade numbers))
  (define grades-test (map number->grade numbers-test))

  (define weights '(1 2 0.5 1 3 1))
  (define weights-test '(2 1 0.5))

  ;; The features with the ids between them.
  (define (columns rows row-ids)
    (match-define (list a b c) (apply map list rows))
    `(("a" ,@a) ("query" ,@row-ids) ("b" ,@b) ("c" ,@c)))

  (define ranker (xgb-ranker-fit X grades #:qid ids #:params quiet))
  (define scores (xgb-ranker-predict ranker X-test))

  (test-case "group sizes, ids and a column of ids are the same queries"
    (define (outcome fitted data-test)
      (list (xgb-ranker-predict fitted data-test)
            (booster-eval-history (booster-of fitted))
            (xgb-ranker-result-feature-importances fitted)))
    (define by-group
      (outcome (xgb-ranker-fit X grades #:group sizes #:sample-weight weights #:params quiet
                               #:eval-set (list (cons X-test grades-test) (cons X grades))
                               #:eval-group (list sizes-test sizes)
                               #:sample-weight-eval-set (list weights-test #f))
               X-test))
    (define by-id
      (outcome (xgb-ranker-fit X grades #:qid ids #:sample-weight weights #:params quiet
                               #:eval-set (list (cons X-test grades-test) (cons X grades))
                               #:eval-qid (list ids-test ids)
                               #:sample-weight-eval-set (list weights-test #f))
               X-test))
    (check-equal? by-id by-group)
    (for ([columns->data (in-list (list columns->table
                                        (lambda (named) (columns->dataframe named 'string))))])
      (define data (columns->data (columns X ids)))
      (define data-test (columns->data (columns X-test ids-test)))
      (define fitted
        (xgb-ranker-fit data grades #:qid "query" #:sample-weight weights #:params quiet
                        #:eval-set (list (cons data-test grades-test) (cons data grades))
                        #:eval-qid '("query" query)
                        #:sample-weight-eval-set (list weights-test #f)))
      (check-equal? (booster-feature-names (booster-of fitted)) '("a" "b" "c"))
      (check-equal? (outcome fitted data-test) by-group)))

  (test-case "a ranker is `train` on a matrix with the same queries"
    (define fitted
      (xgb-ranker-fit X grades #:group sizes #:sample-weight weights #:params quiet
                      #:objective "rank:pairwise"
                      #:learning-rate 0.4
                      #:eval-metric '("ndcg@2" "ndcg@4-")
                      #:eval-set (list (cons X-test grades-test))
                      #:eval-qid (list ids-test)
                      #:sample-weight-eval-set (list weights-test)))
    (define trained
      (train (dmatrix X #:labels grades #:group sizes #:weights weights)
             #:rounds 6
             #:params '((objective . "rank:pairwise") (learning_rate . 0.4) (max_depth . 2)
                                                      (verbosity . 0))
             #:eval-metric '("ndcg@2" "ndcg@4-")
             #:evals (list (cons "validation_0"
                                 (dmatrix X-test #:labels grades-test #:group sizes-test
                                          #:weights weights-test)))
             #:verbose-eval #f))
    (check-equal? (xgb-ranker-predict fitted X-test) (predict trained X-test))
    (check-equal? (booster-eval-history (booster-of fitted)) (booster-eval-history trained)))

  (test-case "a ranker has one output, so #:multi-strategy does not change it"
    (for ([objective (in-list '("rank:ndcg" "rank:map" "rank:pairwise"))])
      (define relevance (if (equal? objective "rank:map") (map (lambda (g) (min g 1)) grades) grades))
      (define (fitted strategy)
        (~> (xgb-ranker-fit X relevance #:qid ids #:objective objective #:params quiet
                            #:multi-strategy strategy)
            xgb-ranker-result-booster
            booster->model-bytes))
      (check-equal? (fitted "multi_output_tree") (fitted #f) objective)))

  (test-case "a weight is one query's"
    (define fitted
      (xgb-ranker-fit X grades #:qid ids #:sample-weight '(1 1 1 1 0 1) #:params quiet))
    (define all-but-one
      (xgb-ranker-fit X grades #:qid ids #:sample-weight (make-list 6 1) #:params quiet))
    (check-equal? (xgb-ranker-predict all-but-one X-test) scores)
    (check-not-equal? (xgb-ranker-predict fitted X-test) scores))

  (test-case "scores by query are the scores by row, divided"
    (define table (columns->table (columns X-test ids-test)))
    (define by-query
      (list (xgb-ranker-predict ranker X-test #:group sizes-test)
            (xgb-ranker-predict ranker X-test #:qid ids-test)
            ;; The model has no names, and the table has a column that is no feature.
            (xgb-ranker-predict ranker table #:qid "query")
            (xgb-ranker-predict ranker table #:qid 'query)))
    (for ([queries (in-list by-query)])
      (check-equal? (append* queries) scores)
      (check-equal? (map length queries) sizes-test))
    (define with-empty (add-between sizes-test 0))
    (check-equal? (map length (xgb-ranker-predict ranker X-test #:group with-empty)) with-empty)
    (define named (xgb-ranker-fit (columns->table (columns X ids)) grades #:qid "query"
                                  #:params quiet))
    (check-equal? (append* (xgb-ranker-predict named table #:qid "query")) scores)
    (check-equal? (xgb-ranker-predict named table) scores))

  (test-case "a ranker takes a column of text"
    (define table (columns->table toy))
    (define rows (length toy-labels))
    (define fitted
      (xgb-ranker-fit table (for/list ([i (in-range rows)]) (modulo i 2))
                      #:group (list 2 (- rows 2))
                      #:categorical #t #:min-child-weight 0 #:params quiet))
    (check-equal? (booster-categories (booster-of fitted)) '(("color" "blue" "green" "red")))
    (check-equal? (map length (xgb-ranker-predict fitted table #:group (list 1 (- rows 1))))
                  (list 1 (- rows 1))))

  (test-case "a fit that stopped early predicts up to its best round"
    (define fitted
      (xgb-ranker-fit X grades #:qid ids #:n-estimators 60 #:learning-rate 1
                      #:eval-set (list (cons X-test grades-test))
                      #:eval-group (list sizes-test)
                      #:early-stopping-rounds 2))
    (define b (booster-of fitted))
    (define rounds (add1 (booster-best-iteration b)))
    (check < rounds (booster-boosted-rounds b))
    (check-equal? (xgb-ranker-predict fitted X-test)
                  (predict b X-test #:iteration-range (cons 0 rounds))))

  (test-case "a gblinear ranker predicts"
    (define fitted
      (xgb-ranker-fit X grades #:qid ids #:n-estimators 3
                      #:params '((booster . "gblinear") (verbosity . 0))))
    (check-equal? (xgb-ranker-predict fitted X-test) (predict (booster-of fitted) X-test)))

  (test-case "the scores of a ranker are printed only on request"
    (define (printed . verbose)
      (with-output-to-string
        (lambda ()
          (keyword-apply xgb-ranker-fit
                         (if (null? verbose) '() '(#:verbose-eval))
                         verbose
                         (list X grades)
                         #:qid ids #:params quiet
                         #:eval-set (list (cons X grades))
                         #:eval-qid (list ids)))))
    (check-equal? (printed) "")
    (check-regexp-match #rx"validation_0-ndcg@32:" (printed #t)))

  (test-case "the hash of the hyperparameters makes the same fit"
    (define params (xgb-ranker-params #:learning-rate 0.4 #:params quiet))
    (check-true (hash-eq? params))
    (check-equal? (xgb-ranker-params #:params params) params)
    (check-equal? (xgb-ranker-predict (xgb-ranker-fit X grades #:qid ids #:params params) X-test)
                  (xgb-ranker-predict
                   (xgb-ranker-fit X grades #:qid ids #:learning-rate 0.4 #:params quiet)
                   X-test))
    (for ([objective (in-list '("rank:ndcg" rank:ndcg rank:map "rank:pairwise"))])
      (check-equal? (hash-ref (xgb-ranker-params #:objective objective) 'objective) objective)))

  (test-case "a result prints its features"
    (check-equal? (format "~a" ranker) "#<xgb-ranker-result: 3 features>")
    (check-equal? (xgb-ranker-result-n-features-in ranker) 3))

  (test-case "a loaded ranker has its scores and its missing marker"
    (define marked
      (xgb-ranker-fit (mark X -999) grades #:qid ids #:missing -999 #:params quiet))
    (for ([(fitted data) (in-dict (list (cons ranker X-test) (cons marked (mark X-test -999))))])
      (check-equal? (xgb-ranker-predict fitted data) scores)
      (for ([copy (in-list (copies (booster-of fitted)))])
        (define loaded (booster->xgb-ranker-result copy))
        (check-equal? (xgb-ranker-predict loaded data) scores)
        (check-equal? (xgb-ranker-result-feature-importances loaded)
                      (xgb-ranker-result-feature-importances fitted)))))

  (test-case "the results of the kinds are not mixed"
    (define regressor (xgb-regressor-fit X numbers #:params quiet))
    (define classifier (xgb-classifier-fit X labels #:params quiet))
    (refused read booster->xgb-regressor-result ("the model is not a regressor" "kind: 'ranker")
             (booster->xgb-regressor-result (booster-of ranker)))
    (refused read booster->xgb-classifier-result ("the model is not a classifier" "kind: 'ranker")
             (booster->xgb-classifier-result (booster-of ranker)))
    (refused read booster->xgb-ranker-result ("the model is not a ranker" "kind: 'regressor")
             (booster->xgb-ranker-result (booster-of regressor)))
    (refused read booster->xgb-ranker-result ("the model is not a ranker" "kind: 'classifier")
             (booster->xgb-ranker-result (booster-of classifier)))
    (refused contract xgb-ranker-predict ("the result argument of")
             (xgb-ranker-predict regressor X))
    (refused contract xgb-regressor-predict ("the result argument of")
             (xgb-regressor-predict ranker X)))

  (test-case "a model of `train` is a ranker if its objective is one"
    (define (train-with objective)
      (train (dmatrix X #:labels grades #:group sizes) #:rounds 2 #:objective objective))
    (define b (train-with "rank:pairwise"))
    (check-equal? (xgb-ranker-predict (booster->xgb-ranker-result b) X-test) (predict b X-test))
    (refused read booster->xgb-ranker-result
             ("the model is not a ranker" "objective: \"reg:squarederror\"")
             (booster->xgb-ranker-result (train-with "reg:squarederror"))))

  (test-case "training goes on from a ranker only with its queries"
    (define b (booster-of ranker))
    (define (go-on data #:from [from b] #:labels [ys #f])
      (train data #:labels ys #:rounds 2 #:from from))
    (for* ([from (in-list (list* b (booster->model-bytes b) (copies b)))]
           [data (in-list (list X (columns->table (columns X ids))))])
      (refused read train
               ("#:from is the model of a ranker, and raw data has no queries"
                "(dmatrix X #:labels y #:group sizes)")
               (go-on data #:labels grades #:from from)))
    (define all-rounds
      (xgb-ranker-fit X grades #:qid ids #:n-estimators 8 #:params '((max_depth . 2))))
    (for ([matrix (in-list (list (dmatrix X #:labels grades #:group sizes)
                                 (dmatrix X #:labels grades #:qid ids)))])
      (define continued (booster->xgb-ranker-result (go-on matrix)))
      (check-equal? (xgb-ranker-predict continued X-test) (xgb-ranker-predict all-rounds X-test))))

  (test-case "a ranker needs its queries once"
    (refused contract xgb-ranker-fit ("a ranker needs #:group or #:qid") (xgb-ranker-fit X grades))
    (define sentence "#:group and #:qid describe the same thing; give one")
    (refused contract xgb-ranker-fit (sentence) (xgb-ranker-fit X grades #:group sizes #:qid ids))
    (refused contract xgb-ranker-predict (sentence)
             (xgb-ranker-predict ranker X-test #:group sizes-test #:qid ids-test)))

  (test-case "the queries have every row, in order"
    (define sum "the group sizes sum to 91, but there are 90 rows")
    (refused contract xgb-ranker-fit ("the #:group argument of" sum)
             (xgb-ranker-fit X grades #:group (cons 1 sizes)))
    (refused contract xgb-ranker-predict ("the #:group argument of" sum)
             (xgb-ranker-predict ranker X #:group (cons 1 sizes)))
    (refused contract xgb-ranker-fit ("the #:qid argument of" "1" "90")
             (xgb-ranker-fit X grades #:qid '(1)))
    (refused contract xgb-ranker-predict ("the #:qid argument of" "1" "40")
             (xgb-ranker-predict ranker X-test #:qid '(1)))
    (define descends
      "#:qid decreases, but the rows of a query must be together and the ids ascend")
    (refused read xgb-ranker-fit (descends "row: 10") (xgb-ranker-fit X grades #:qid (reverse ids)))
    (refused read xgb-ranker-predict (descends "row: 20")
             (xgb-ranker-predict ranker X-test #:qid (reverse ids-test)))
    (refused contract xgb-ranker-predict ("the #:qid argument of" "\"query\"")
             (xgb-ranker-predict ranker X-test #:qid "query")))

  ;; XGBoost would end the process.
  (define two-grades (map (lambda (grade) (quotient grade 2)) grades))
  (define with-empty-query (append sizes '(0)))
  (define no-empty-query "query 6 has no rows, and the objective \"rank:map\" cannot train with one")

  (test-case "a fit refuses a query without rows if its objective is \"rank:map\""
    (define (fit keywords)
      (keyword-apply/dict xgb-ranker-fit keywords (list X two-grades)
                          #:group with-empty-query #:n-estimators 2))
    (define (params-with key objective)
      (list '#:params (cons key objective)))
    (for ([keywords (in-list
                     (list '((#:objective . "rank:map"))
                           '((#:objective . rank:map))
                           (list (params-with 'objective "rank:map"))
                           (list (params-with "objective" 'rank:map))
                           (list (params-with '#:objective "rank:map"))
                           (list (cons '#:params (xgb-ranker-params #:objective "rank:map")))
                           (list '(#:objective . "rank:map")
                                 (params-with 'objective "rank:ndcg"))))])
      (with-check-info (['keywords keywords])
        (refused contract xgb-ranker-fit ("the #:group argument of" no-empty-query) (fit keywords))))
    (for ([keywords (in-list
                     (list '()
                           '((#:objective . "rank:pairwise"))
                           (list '(#:objective . "rank:ndcg")
                                 (params-with 'objective "rank:map"))))])
      (check-pred xgb-ranker-result? (fit keywords))))

  (test-case "an evaluation set of \"rank:map\" may have a query without rows"
    (define (scores-with sizes-of-set)
      (booster-eval-history
       (booster-of
        (xgb-ranker-fit X two-grades #:group sizes #:objective "rank:map" #:params quiet
                        #:eval-set (list (cons X two-grades))
                        #:eval-group (list sizes-of-set)))))
    (match-define `(("validation_0" ("map@32" . ,scores))) (scores-with with-empty-query))
    (check-equal? (length scores) 6))

  (test-case "training on a DMatrix refuses a query without rows if the objective is \"rank:map\""
    (define dm (dmatrix X #:labels two-grades #:group with-empty-query))
    (define (params objective)
      (list (cons 'objective objective) '(verbosity . 0)))
    (define (check-refused-by who thunk #:query [query 6])
      (check-refused 'read who (list "a query has no rows, and the objective \"rank:map\""
                                     (format "query: ~a" query))
                     thunk))
    (check-refused-by 'train (lambda () (train dm #:params (params "rank:map") #:rounds 1)))
    (check-refused-by 'train (lambda () (train dm #:objective "rank:map" #:rounds 1)))
    (define of-map
      (train (dmatrix X #:labels two-grades #:group sizes) #:params (params "rank:map") #:rounds 1))
    (check-refused-by 'train (lambda () (train dm #:from of-map #:rounds 1)))
    (check-refused-by 'booster-update-one-iter! (lambda () (booster-update-one-iter! of-map 1 dm)))
    (check-refused-by 'cv
                      #:query 2
                      (lambda () (cv dm #:params (params "rank:map") #:rounds 1 #:folds 2)))
    (check-equal? (booster-boosted-rounds (train dm #:params (params "rank:ndcg") #:rounds 1)) 1))

  ;; XGBoost would read past the end of the weights.
  (define no-query-weights "the booster gblinear cannot train with a weight for each query")

  (test-case "a fit refuses a weight for each query if its booster is gblinear"
    (for* ([params (in-list (list '((booster . "gblinear"))
                                  '(("booster" . gblinear))
                                  '((#:booster . #:gblinear))
                                  (hash 'booster "gblinear")
                                  (xgb-ranker-params #:params '((booster . gblinear)))))]
           [queries (in-list `((#:qid . ,ids) (#:group . ,sizes)))])
      (with-check-info (['params params] ['queries queries])
        (refused contract xgb-ranker-fit ("the #:sample-weight argument of" no-query-weights)
                 (keyword-apply/dict xgb-ranker-fit (list queries) (list X grades)
                                     #:sample-weight weights #:params params))))
    (check-pred xgb-ranker-result?
                (xgb-ranker-fit (take X 4) (take grades 4) #:qid '(0 1 2 3)
                                #:sample-weight '(1 2 1 1) #:n-estimators 2
                                #:params '((booster . "gblinear") (verbosity . 0)))))

  (test-case "gblinear does not train on a DMatrix with a weight for each query"
    (define linear '((booster . "gblinear") (objective . "rank:ndcg") (verbosity . 0)))
    (define (matrix query-weights)
      (dmatrix X #:labels grades #:group sizes #:weights query-weights))
    (define dm (matrix weights))
    (define of-linear (train (matrix #f) #:params linear #:rounds 1))
    (define ones (make-list 90 1))
    (define (own-objective _predictions _dtrain)
      (values ones ones))
    (define (check-refused-by who thunk #:counts [counts '("weights: 6" "rows: 90")])
      (check-refused 'read who (cons no-query-weights counts) thunk))
    (check-refused-by 'train (lambda () (train dm #:params linear #:rounds 1)))
    (check-refused-by 'train
                      (lambda () (train dm #:params linear #:objective-fn own-objective #:rounds 1)))
    (check-refused-by 'train (lambda () (train dm #:from of-linear #:rounds 1)))
    (check-refused-by 'cv
                      #:counts '("weights: 3")
                      (lambda () (cv dm #:params linear #:rounds 1 #:folds 2)))
    (check-refused-by 'booster-update-one-iter!
                      (lambda () (booster-update-one-iter! of-linear 1 dm)))
    (check-refused-by 'booster-train-one-iter!
                      (lambda () (booster-train-one-iter! of-linear 1 dm ones ones)))
    (check-equal? (booster-boosted-rounds (train dm #:rounds 1 #:objective "rank:ndcg")) 1))

  (test-case "query ids are integers from 0 to 4294967295"
    (define (fit . first-ids)
      (xgb-ranker-fit (take X 4) (take grades 4) #:qid (append first-ids '(4294967295 4294967295))
                      #:params quiet))
    (check-pred xgb-ranker-result? (fit 0 0))
    (for ([id (in-list '(1.0 -1 4294967296))])
      (refused read xgb-ranker-fit ("#:qid" "row: 0") (fit id id))))

  (test-case "a weight for each query"
    (refused contract xgb-ranker-fit ("the #:sample-weight argument of" "90 values for 6 groups")
             (xgb-ranker-fit X grades #:qid ids #:sample-weight (make-list 90 1)))
    (refused contract xgb-ranker-fit ("the #:sample-weight argument of" "90 values for 6 groups")
             (xgb-ranker-fit X grades #:group sizes #:sample-weight (make-list 90 1)))
    (for ([(keyword queries) (in-dict (list (cons '#:eval-group sizes-test)
                                            (cons '#:eval-qid ids-test)))])
      (refused contract xgb-ranker-fit
               ("the #:sample-weight-eval-set argument of"
                "evaluation set \"validation_0\": 40 values for 3 groups")
               (keyword-apply xgb-ranker-fit (list keyword) (list (list queries)) (list X grades)
                              #:qid ids
                              #:eval-set (list (cons X-test grades-test))
                              #:sample-weight-eval-set (list (make-list 40 1))))))

  (test-case "each evaluation set has its queries once"
    (define one-set (list (cons X-test grades-test)))
    (define two-sets (list (cons X-test grades-test) (cons X grades)))
    (refused contract xgb-ranker-fit ("#:eval-set needs #:eval-group or #:eval-qid")
             (xgb-ranker-fit X grades #:qid ids #:eval-set one-set))
    (refused contract xgb-ranker-fit
             ("#:eval-group and #:eval-qid describe the same thing; give one")
             (xgb-ranker-fit X grades #:qid ids #:eval-set one-set
                             #:eval-group (list sizes-test) #:eval-qid (list ids-test)))
    (define count "there are 2 evaluation sets, but 1 entry")
    (refused contract xgb-ranker-fit ("the #:eval-group argument of" count)
             (xgb-ranker-fit X grades #:qid ids #:eval-set two-sets #:eval-group (list sizes-test)))
    (refused contract xgb-ranker-fit ("the #:eval-qid argument of" count)
             (xgb-ranker-fit X grades #:qid ids #:eval-set two-sets #:eval-qid (list ids-test)))
    (refused contract xgb-ranker-fit
             ("the #:eval-group argument of" "evaluation set \"validation_1\":"
              "the group sizes sum to 40, but there are 90 rows")
             (xgb-ranker-fit X grades #:qid ids #:eval-set two-sets
                             #:eval-group (list sizes-test sizes-test)))
    (refused contract xgb-ranker-fit
             ("the #:eval-qid argument of" "evaluation set \"validation_1\":" "40" "90")
             (xgb-ranker-fit X grades #:qid ids #:eval-set two-sets
                             #:eval-qid (list ids-test ids-test)))
    (for ([keyword (in-list '(#:eval-group #:eval-qid))])
      (refused contract xgb-ranker-fit
               ((format "the ~a argument of" keyword) "evaluation set \"validation_0\": expected a")
               (keyword-apply xgb-ranker-fit (list keyword) '((#f)) (list X grades)
                              #:qid ids #:eval-set one-set)))
    (refused read xgb-ranker-fit
             ("#:eval-qid decreases" "row: 20" "evaluation set: \"validation_0\"")
             (xgb-ranker-fit X grades #:qid ids #:eval-set one-set
                             #:eval-qid (list (reverse ids-test)))))

  (test-case "a ranker has a ranking objective"
    (define sentence "expected \"rank:ndcg\", \"rank:map\" or \"rank:pairwise\"")
    (for ([objective (in-list '("reg:squarederror" rank:other #f))])
      (refused contract xgb-ranker-fit ("the #:objective argument of" sentence)
               (xgb-ranker-fit X grades #:qid ids #:objective objective))
      (refused contract xgb-ranker-params ("the #:params argument of" "objective: expected")
               (xgb-ranker-params #:params (list (cons 'objective objective))))))

  (test-case "the arguments for the queries are not hyperparameters"
    (for ([(key place) (in-dict '((group . "#:group") (qid . "#:qid") (eval_group . "#:eval-group")
                                                      (eval-qid . "#:eval-qid")))])
      (refused contract xgb-ranker-fit
               ("the #:params argument of"
                (format "~a is not a hyperparameter here; use ~a" key place))
               (xgb-ranker-fit X grades #:qid ids #:params (list (cons key ids))))))

  (test-case "`train` does not take the hyperparameters of a ranker"
    (refused contract train ("the #:params argument of" "this is for a fit")
             (train X #:labels grades #:params (xgb-ranker-params))))

  (test-case "XGBoost refuses a relevance that its objective does not have"
    (define (check-relevance objective sentence)
      (define too-high (cons 32 (rest grades)))
      (check-exn (lambda (e)
                   (define message (exn-message e))
                   (and (regexp-match? #rx"^xgb-ranker-fit: " message)
                        (regexp-match? sentence message)))
                 (lambda ()
                   (xgb-ranker-fit X too-high #:qid ids #:objective objective #:params quiet))))
    (check-relevance "rank:ndcg" #rx"Relevance degress must be lesser than or equal to 31")
    (check-relevance "rank:map" #rx"binary")))
