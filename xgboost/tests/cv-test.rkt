#lang racket/base

;; Cross-validation: each fold is the training of its rows, and the result has the
;; scores of all.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in polars column-names ref series->list)
           (only-in racket/dict dict-keys dict-ref dict-remove dict-set in-dict keyword-apply/dict)
           (only-in racket/list
                    append-map
                    argmin
                    count
                    make-list
                    range
                    take)
           (only-in racket/match match-define match-lambda)
           (only-in racket/port with-output-to-string)
           (only-in racket/string string-split)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "cv-data.rkt"
           (except-in "input-kinds.rkt" column-names))

  (define given-folds
    (list (range 0 20) (range 15 37) '(59 3 41 7)))

  ;; A model's scores, as '(("train-rmse" 1.5 ...) ...).
  (define (model->table model)
    (for*/list ([(set metrics) (in-dict (booster-eval-history model))]
                [(metric scores) (in-dict metrics)])
      (cons (string-append set "-" metric) scores)))

  ;; The scores that `cv` has to give for the folds' own.
  (define (combined tables)
    (for*/list ([key (in-list (dict-keys (car tables)))]
                [(suffix statistic) (in-dict (list (cons "-mean" mean) (cons "-std" deviation)))])
      (cons (string-append key suffix)
            (apply map
                   (lambda by-fold (statistic by-fold))
                   (for/list ([table (in-list tables)]) (dict-ref table key))))))

  (define (mean numbers)
    (/ (apply + numbers) (length numbers)))

  (define (deviation numbers)
    (define center (mean numbers))
    (~> (for/list ([number (in-list numbers)]) (* (- number center) (- number center))) mean sqrt))

  (define class-params (append '((objective . "multi:softprob") (num_class . 3)) quiet))

  (define (check-tables actual expected)
    (check-equal? (dict-keys actual) (dict-keys expected))
    (for ([(key scores) (in-dict expected)])
      (check-equal? (length (dict-ref actual key)) (length scores))
      (for ([a (in-list (dict-ref actual key))]
            [e (in-list scores)])
        (check-= a e 1e-12 key))))

  ;; Checks that `cv` on `whole` is a training for each fold on `(part rows)`, made by
  ;; hand of the rows given.
  (define (check-folds whole part folds params)
    (define result
      (cv whole #:params params #:rounds 5 #:folds folds #:keep-models? #t))
    (define by-hand
      (for/list ([test (in-list (cv-result-folds result))])
        (define dtrain (part (complement test (dmatrix-rows whole))))
        (train dtrain #:params params #:rounds 5 #:verbose-eval #f
               #:evals (list (cons "train" dtrain) (cons "test" (part test))))))
    (check-equal? (length (cv-result-models result)) (length by-hand))
    (for ([model (in-list (cv-result-models result))]
          [trained (in-list by-hand)])
      (check-equal? (booster->model-bytes model) (booster->model-bytes trained))
      (check-equal? (booster-eval-history model) (booster-eval-history trained)))
    (check-tables (cv-result-scores result) (combined (map model->table by-hand))))

  (test-case "each fold is trained on its rows, with their weights"
    (define params (cons '(objective . "reg:squarederror") quiet))
    (define (part indexes)
      (dmatrix (values-at rows indexes)
               #:labels (values-at labels indexes)
               #:weights (values-at weights indexes)))
    (define whole (part (range n)))
    (check-folds whole part given-folds params)
    (check-not-equal? (cv whole #:params params #:folds given-folds)
                      (cv data #:params params #:folds given-folds)))

  (test-case "each fold is trained with the bounds of its rows"
    (define lower (map (lambda (label) (+ 6.0 label)) labels))
    (define upper
      (for/list ([bound (in-list lower)] [i (in-naturals)])
        (if (zero? (modulo i 4)) +inf.0 (+ bound (modulo i 3)))))
    (define (part indexes)
      (dmatrix (values-at rows indexes)
               #:label-lower-bound (values-at lower indexes)
               #:label-upper-bound (values-at upper indexes)))
    (define params
      (append '((objective . "survival:aft")
                (eval_metric . "aft-nloglik")
                (eval_metric . "interval-regression-accuracy"))
              quiet))
    (check-folds (part (range n)) part given-folds params))

  (test-case "each fold is trained from the margins of its rows, one for each class"
    (define margins
      (for/list ([i (in-range n)])
        (for/list ([class (in-range 3)]) (/ (modulo (* (add1 i) (+ class 2)) 7) 3.0))))
    (define (part indexes)
      (dmatrix (values-at rows indexes)
               #:labels (values-at classes indexes)
               #:base-margin (values-at margins indexes)))
    (check-folds (part (range n)) part given-folds class-params))

  (test-case "each fold has the features' names, types and weights"
    (define (part indexes)
      (dmatrix (values-at rows indexes)
               #:labels (values-at labels indexes)
               #:feature-names '("a" "b" "c")
               #:feature-types '("float" "float" "q")
               #:feature-weights '(1.0 0.0 1.0)))
    (define whole (part (range n)))
    (check-folds whole part given-folds quiet)
    (for ([model (in-list (cv-result-models (cv whole #:params quiet #:keep-models? #t)))])
      (check-equal? (booster-feature-names model) '("a" "b" "c"))
      (check-equal? (booster-feature-types model) '("float" "float" "q"))))

  (test-case "a fold of ranking data has whole queries, with their weights"
    (define (scores part folds)
      (define whole (part (range n)))
      (check-folds whole part folds ranking-params)
      (cv-result-scores (cv whole #:params ranking-params #:folds folds)))
    (define given (list (append-map query-rows '(0 3 4)) (append-map query-rows '(2 11))))
    (for ([folds (in-list (list 4 given))])
      (check-not-equal? (scores ranking-data folds) (scores weighted-ranking-data folds))))

  (test-case "the queries of a given fold may come in any order, and more than once"
    (define data (weighted-ranking-data (range n)))
    (define queries '(5 1 1 8))
    (define test (append-map query-rows queries))
    (define given (complement test))
    (match-define (list model)
      (cv-result-models (cv data #:params ranking-params #:rounds 3 #:keep-models? #t
                            #:folds (list (cons (list->vector given) test)))))
    (define dtest (cadr (booster-cache model)))
    (check-equal? (dmatrix->list dtest) (values-at rows test))
    (check-equal? (dmatrix-group-ptr dtest) '(0 2 9 16 24))
    (check-equal? (dmatrix-weight dtest) (values-at query-weights queries)))

  (test-case "the folds of a result give the same scores"
    (define (check-again X params #:stratified? [stratified? #f])
      (define first-result
        (cv X #:params params #:rounds 4 #:folds 4 #:random-state 5 #:stratified? stratified?))
      (define again (cv X #:params params #:rounds 4 #:folds (cv-result-folds first-result)))
      (check-equal? again first-result))
    (check-again data quiet)
    (check-again (dmatrix rows #:labels classes) class-params #:stratified? #t)
    (check-again (weighted-ranking-data (range n)) ranking-params))

  (test-case "a list of the rows to test is the pair of the others and them"
    (define pairs
      (for/list ([test (in-list given-folds)]) (cons (complement test) test)))
    (define vectors
      (for/list ([test (in-list given-folds)]) (list->vector test)))
    (define (scores folds)
      (cv-result-scores (cv data #:params quiet #:rounds 4 #:folds folds)))
    (check-equal? (scores pairs) (scores given-folds))
    (check-equal? (scores vectors) (scores given-folds))
    (check-equal? (cv-result-folds (cv data #:params quiet #:rounds 1 #:folds pairs)) pairs))

  (test-case "without early stopping a result has every round, and no models"
    (define result (cv data #:params quiet #:rounds 7))
    (match-define (cv-result scores best-iteration best-score folds models) result)
    (check-equal? (dict-keys scores)
                  '("train-rmse-mean" "train-rmse-std" "test-rmse-mean" "test-rmse-std"))
    (check-equal? (map length (map cdr scores)) '(7 7 7 7))
    (check-false (or best-iteration best-score models))
    (check-equal? (length folds) 3))

  (test-case "without a round there are folds but no scores"
    (define result (cv data #:params quiet #:rounds 0 #:keep-models? #t))
    (check-equal? (cv-result-scores result) '())
    (check-equal? (map booster-boosted-rounds (cv-result-models result)) '(0 0 0)))

  ;; Early stopping that is certain to come: the rounds grow worse.
  (define stop-params (append '((eta . 1.0) (min_child_weight . 0) (max_depth . 6)) quiet))

  (test-case "early stopping goes by the mean of the last metric of the test sets"
    (define (fit patience)
      (cv data #:params stop-params #:rounds 60 #:eval-metric '("rmse" "mae") #:keep-models? #t
          #:early-stopping-rounds patience))
    (define all (fit #f))
    (define stopped (fit 5))
    (define means (dict-ref (cv-result-scores all) "test-mae-mean"))
    (define best (cv-result-best-iteration stopped))
    (check-true (< best 50))
    (check-equal? (cv-result-best-score stopped) (list-ref means best))
    (check-equal? (cv-result-best-score stopped) (apply min (take means (+ best 6))))
    (check-equal? (cv-result-scores stopped)
                  (for/list ([(key scores) (in-dict (cv-result-scores all))])
                    (cons key (take scores (add1 best)))))
    (for ([model (in-list (cv-result-models stopped))])
      (check-equal? (booster-boosted-rounds model) (+ best 6))
      (check-equal? (booster-best-iteration model) best)))

  (test-case "the scores are not cut when the rounds run out"
    (define result
      (cv data #:params stop-params #:rounds 6 #:early-stopping-rounds 6 #:maximize? #t))
    (define means (dict-ref (cv-result-scores result) "test-rmse-mean"))
    (check-equal? (length means) 6)
    (check-equal? (cv-result-best-score result) (apply max means)))

  (define (stop-after stopping-round)
    (training-callback #:after-iteration (lambda (_models round _scores) (= round stopping-round))))

  (test-case "a stop by a callback cuts the scores only with early stopping"
    (define (rounds-of . callbacks)
      (define result (cv data #:params stop-params #:rounds 40 #:callbacks callbacks))
      (values (length (cdar (cv-result-scores result))) (cv-result-best-iteration result)))
    (define-values (rounds best) (rounds-of (stop-after 3)))
    (check-equal? (list rounds best) '(4 #f))
    (define-values (cut-rounds cut-best)
      (rounds-of (stop-after 3) (early-stopping #:rounds 30 #:data-name "train" #:maximize? #t)))
    (check-equal? (list cut-rounds cut-best) '(1 0))
    (define stop-before
      (training-callback #:before-iteration (lambda (_models round _scores) (= round 3))))
    (define-values (before-rounds before-best)
      (rounds-of stop-before (early-stopping #:rounds 30 #:data-name "train" #:maximize? #t)))
    (check-equal? (list before-rounds before-best) '(3 0)))

  (test-case "hooks get the folds' boosters, and the mean and deviation of a round's scores"
    (define events '())
    (define (note! . event)
      (set! events (cons event events)))
    (define ((note-round kind) models round scores)
      (check-equal? (length models) 3)
      (check-true (andmap booster? models))
      (note! kind round scores (map booster-boosted-rounds models))
      (unless (null? scores)
        (define rounds-so-far (length (cdar (booster-eval-history* (car models)))))
        (check-equal? rounds-so-far (if (eq? kind 'after) (add1 round) round))))
    (define (booster-eval-history* model)
      (dict-ref (booster-eval-history model) "test"))
    (define kept #f)
    (define callback
      (training-callback #:before-training (lambda (models) (note! 'before-training models))
                         #:before-iteration (note-round 'before)
                         #:after-iteration (note-round 'after)
                         #:after-training (lambda (models) (set! kept models))))
    (define result
      (cv data #:params quiet #:rounds 3 #:callbacks (list callback) #:keep-models? #t))
    (define scores (cv-result-scores result))
    (define (scores-in round)
      (for/list ([set (in-list '("train" "test"))])
        (define (statistic name)
          (list-ref (dict-ref scores (string-append set "-rmse-" name)) round))
        (list set (cons "rmse" (cons (statistic "mean") (statistic "std"))))))
    (define models (cv-result-models result))
    (check-equal? (reverse events)
                  `((before-training ,models)
                    (before 0 () (0 0 0))
                    (after 0 ,(scores-in 0) (1 1 1))
                    (before 1 ,(scores-in 0) (1 1 1))
                    (after 1 ,(scores-in 1) (2 2 2))
                    (before 2 ,(scores-in 1) (2 2 2))
                    (after 2 ,(scores-in 2) (3 3 3))))
    (check-equal? kept models))

  (test-case "a schedule of learning rates is that of every fold"
    (define rates '(0.5 0.25 0.125 0.0625))
    (define (model-of dtrain)
      (train dtrain #:params quiet #:rounds 4 #:callbacks (list (learning-rate-scheduler rates))))
    (define result
      (cv data #:params quiet #:rounds 4 #:keep-models? #t
          #:callbacks (list (learning-rate-scheduler rates))))
    (for ([model (in-list (cv-result-models result))])
      (define dtrain (car (booster-cache model)))
      (check-equal? (booster->model-bytes model) (booster->model-bytes (model-of dtrain)))))

  (test-case "a custom objective and metric get each fold's margins and data"
    (define (squares margins dm)
      (values (map - (f32vector->list margins) (dmatrix-label dm))
              (make-list (dmatrix-rows dm) 1.0)))
    (define seen '())
    (define (rows-seen margins dm)
      (set! seen (cons (dmatrix-rows dm) seen))
      (list (cons "rows" (dmatrix-rows dm)) (cons "first" (car (f32vector->list margins)))))
    (define result
      (cv data #:params quiet #:rounds 2 #:folds given-folds #:keep-models? #t
          #:objective-fn squares #:metric-fn rows-seen))
    (define a-round '(40 20 38 22 56 4))
    (check-equal? (reverse seen) (append a-round a-round))
    (check-equal? (dict-ref (cv-result-scores result) "test-rows-mean")
                  (make-list 2 (/ 46.0 3)))
    (for ([model (in-list (cv-result-models result))])
      (match-define (list dtrain dtest) (booster-cache model))
      (define trained
        (train dtrain #:params quiet #:rounds 2 #:objective-fn squares #:verbose-eval #f
               #:evals (list (cons "train" dtrain) (cons "test" dtest)) #:metric-fn rows-seen))
      (check-equal? (booster-eval-history model) (booster-eval-history trained))))

  (test-case "the kept models' histories average to the scores"
    (for ([patience (in-list '(#f 5))])
      (define result
        (cv data #:params stop-params #:rounds 30 #:keep-models? #t
            #:early-stopping-rounds patience))
      (define scores (cv-result-scores result))
      (define rounds (length (cdar scores)))
      (check-tables scores
                    (combined (for/list ([model (in-list (cv-result-models result))])
                                (for/list ([(key all) (in-dict (model->table model))])
                                  (cons key (take all rounds))))))))

  (test-case "without #:keep-models? the folds' boosters and data are given back"
    (define (alive-after keep-models?)
      (define boxes '())
      (define (note! models)
        (set! boxes
              (for*/list ([model (in-list models)]
                          [object (in-list (cons model (booster-cache model)))])
                (make-weak-box object))))
      (define result
        (cv data #:params quiet #:rounds 2 #:keep-models? keep-models? #:early-stopping-rounds 2
            #:callbacks (list (training-callback #:before-training note!))))
      (collect-garbage)
      (collect-garbage)
      (define alive (count weak-box-value boxes))
      (check-equal? (length (cv-result-folds result)) 3)
      alive)
    (check-equal? (alive-after #f) 0)
    (check-equal? (alive-after #t) 9))

  (test-case "a DataFrame of the scores has their names and values"
    (define result (cv data #:params quiet #:rounds 4 #:eval-metric '("mae" "rmse")))
    (define frame (cv-result->dataframe result))
    (check-equal? (column-names frame) (dict-keys (cv-result-scores result)))
    (check-equal? (length (column-names frame)) 8)
    (for ([(name scores) (in-dict (cv-result-scores result))])
      (check-equal? (series->list (ref frame name)) scores))
    (define none (cv data #:params quiet #:rounds 0))
    (check-equal? (column-names (cv-result->dataframe none)) '()))

  (test-case "scores are printed with their deviation, and only when asked for"
    (define result (cv data #:params quiet #:rounds 5))
    (define (lines verbose-eval)
      (~> (with-output-to-string
            (lambda () (cv data #:params quiet #:rounds 5 #:verbose-eval verbose-eval)))
          (string-split "\n")))
    (define (five-decimals key round)
      (~> result cv-result-scores (dict-ref key) (list-ref round) (real->decimal-string 5)))
    (define (line round)
      (apply string-append
             (format "[~a]" round)
             (for/list ([set (in-list '("train" "test"))])
               (define key (string-append set "-rmse"))
               (format "\t~a:~a+~a" key
                       (five-decimals (string-append key "-mean") round)
                       (five-decimals (string-append key "-std") round)))))
    (check-equal? (lines 3) (map line '(0 3 4)))
    (check-equal? (lines #t) (map line (range 5)))
    (check-equal? (lines #f) '())
    (check-equal? (with-output-to-string (lambda () (cv data #:params quiet #:rounds 2))) ""))

  (test-case "every kind of data gives the scores of its DMatrix"
    (define names '("a" "b" "c"))
    (define expected
      (cv (dmatrix rows #:labels labels #:weights weights) #:params quiet #:rounds 3))
    (for ([kind (in-list data-kinds)])
      (define-values (X ncol) (kind-input kind rows))
      (check-equal? (cv X #:ncol ncol #:labels labels #:weights weights #:params quiet #:rounds 3)
                    expected))
    (define cells
      (for/list ([row (in-list rows)] [label (in-list labels)] [weight (in-list weights)])
        (append row (list label weight))))
    (for ([rows->X (in-list (list rows->table rows->dataframe))])
      (check-equal? (cv (rows->X cells (append names '("y" "w")))
                        #:labels "y" #:weights 'w #:params quiet #:rounds 3)
                    expected)))

  (test-case "the missing value and the columns of the data are those given"
    (define all (cv data #:params quiet #:rounds 3))
    (define missing (cv rows #:labels labels #:missing 2.0 #:params quiet #:rounds 3))
    (check-equal? missing
                  (cv (dmatrix rows #:labels labels #:missing 2.0) #:params quiet #:rounds 3))
    (check-not-equal? missing all)
    (define table (rows->table rows '("a" "b" "c")))
    (define selected
      (cv table #:labels labels #:columns '("b" c) #:params quiet #:rounds 3))
    (check-equal? selected
                  (cv (dmatrix (map cdr rows) #:labels labels) #:params quiet #:rounds 3))
    (check-not-equal? selected all))

  (test-case "the number of classes and the verbosity can be keywords"
    (define data (dmatrix rows #:labels classes))
    (check-equal? (cv data #:params quiet #:rounds 3 #:objective "multi:softprob" #:num-class 3)
                  (cv data #:params class-params #:rounds 3))
    (define (verbosity-after verbosity)
      (cv data #:rounds 1 #:verbosity verbosity)
      (regexp-match #rx"\"verbosity\":[0-9]" (xgboost-global-config)))
    (check-equal? (map verbosity-after '(0 1 0))
                  '(("\"verbosity\":0") ("\"verbosity\":1") ("\"verbosity\":0"))))

  (test-case "the keywords for parameters are those of train"
    (define (scores params)
      (cv-result-scores (cv data #:params params #:rounds 3)))
    (for ([(param keywords) (in-dict '(((eta . 0.9) (#:eta . 0.9))
                                       ((max_depth . 1) (#:max-depth . 1))
                                       ((objective . "reg:absoluteerror")
                                        (#:objective . "reg:absoluteerror"))
                                       ((eval_metric . "mae") (#:eval-metric . "mae"))))])
      (define by-keyword
        (cv-result-scores (keyword-apply/dict cv keywords (list data)
                                              #:params (dict-remove quiet (car param))
                                              #:rounds 3)))
      (check-equal? by-keyword (scores (dict-set quiet (car param) (cdr param))))
      (check-not-equal? by-keyword (scores quiet))))

  (test-case "the examples of the reference and the guide"
    (define houses
      (rows->table (for/list ([row (in-list rows)] [label (in-list labels)])
                     (append row (list label)))
                   '("area" "rooms" "age" "price")))
    (define r
      (cv houses #:labels "price" #:folds 5 #:rounds 200 #:early-stopping-rounds 20))
    (define best (cv-result-best-iteration r))
    (check-equal? (length (column-names (cv-result->dataframe r))) 4)
    (define final (train houses #:labels "price" #:rounds (add1 best)))
    (check-equal? (booster-boosted-rounds final) (add1 best))
    (check-equal? (cv-result-folds (cv data #:folds (list (range 0 20) (range 20 40))))
                  (list (range 0 20) (range 20 40)))
    (define later (list (cons (range 0 20) (range 20 30)) (cons (range 0 30) (range 30 40))))
    (check-equal? (cv-result-folds (cv data #:folds later)) later)
    (define (good-enough? _models _round scores)
      (define score (~> scores (dict-ref "test") (dict-ref "rmse")))
      (< (car score) 0.1))
    (define stopped
      (cv data #:rounds 2 #:callbacks (list (training-callback #:after-iteration good-enough?))))
    (check-equal? (length (cdar (cv-result-scores stopped))) 2)
    (define by-depth
      (for/list ([depth (in-list '(1 2 6))])
        (cons depth
              (cv-result-best-score
               (cv houses #:labels "price" #:max-depth depth #:rounds 200
                   #:early-stopping-rounds 20)))))
    (check-pred (match-lambda [(cons (? exact-integer?) (? flonum?)) #t] [_ #f])
                (argmin cdr by-depth))))
