#lang racket/base

;; A weight for each query, where XGBoost would look up one for each row.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in compiler/find-exe find-exe)
           (only-in ffi/vector list->f32vector)
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           racket/runtime-path
           (only-in racket/string string-prefix? string-split string-trim)
           (only-in racket/system system*)
           rackunit
           (only-in threading ~>)
           (only-in "../core/booster.rkt"
                    booster-objective
                    booster-set-params!
                    booster-traits
                    traits-metrics)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-serialize-to-bytes
                               booster-train-one-iter!
                               booster-update-one-iter!))
           "../main.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!)
           "refusal.rkt")

  (define-runtime-path main-file "../main.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))

  (define two-queries '(12 12))
  (define query-weights '(1 2))
  (define row-weights (for/list ([i (in-range 24)]) (add1 (modulo i 3))))
  (define one-row-queries (make-list 24 1))
  (define quiet '((verbosity . 0) (nthread . 1)))

  (define (classes n)
    (for/list ([i (in-range 24)]) (modulo i n)))
  (define positive (for/list ([i (in-range 24)]) (add1 (modulo i 7))))

  ;; -> labels and other parameters
  (define objectives
    (hash "binary:hinge" (list (classes 2))
          "binary:logistic" (list (classes 2))
          "binary:logitraw" (list (classes 2))
          "count:poisson" (list positive)
          "multi:softmax" (list (classes 3) '(num_class . 3))
          "multi:softprob" (list (classes 3) '(num_class . 3))
          "rank:map" (list (classes 2))
          "rank:ndcg" (list (classes 3))
          "rank:pairwise" (list (classes 3))
          "reg:absoluteerror" (list positive)
          "reg:expectileerror" (list positive '(expectile_alpha . 0.4))
          "reg:gamma" (list positive)
          "reg:logistic" (list (classes 2))
          "reg:normal" (list positive)
          "reg:pseudohubererror" (list positive)
          "reg:quantileerror" (list positive '(quantile_alpha . 0.4))
          "reg:squarederror" (list positive)
          "reg:squaredlog1perror" (list positive)
          "reg:squaredlogerror" (list positive)
          "reg:tweedie" (list positive)
          "survival:aft" (list positive)
          "survival:cox" (list positive)))

  (define (ranks? objective)
    (string-prefix? objective "rank:"))

  (define (params-of objective)
    (match-define (cons _ params) (hash-ref objectives objective))
    `((objective . ,objective) ,@params ,@quiet))

  ;; layout: a procedure that takes the DMatrix, or the keywords #:group and #:weights
  (define (data objective layout #:make [make dmatrix])
    (match-define (cons labels _) (hash-ref objectives objective))
    (define dm
      (if (procedure? layout)
          (make rows #:labels labels)
          (make rows #:labels labels #:group (car layout) #:weights (cadr layout))))
    (when (procedure? layout)
      (layout dm))
    (when (equal? objective "survival:aft")
      (dmatrix-set-label-lower-bound! dm labels)
      (dmatrix-set-label-upper-bound! dm labels))
    dm)

  (define (weigh-queries! dm)
    (dmatrix-set-group! dm two-queries)
    (dmatrix-set-weight! dm query-weights))

  (define by-query (list two-queries query-weights))

  (define (row-weights-problem objective)
    (list "the objective takes a weight for each row, and the data has one for each query"
          "make the DMatrix without #:group and #:qid, or without the weights"
          (format "objective: ~s" objective)
          "weights: 2"
          "rows: 24"))

  (define (new-booster params)
    (define b (booster))
    (booster-set-params! b params)
    b)

  ;; What XGBoost names in the error for an unknown one, as "Objective candidate: reg:gamma".
  (define (candidates kind pattern)
    (define message
      (with-handlers ([exn:fail? exn-message])
        (define b (booster))
        (booster-set-param! b kind "nothing")
        (booster-config b)))
    (map cadr (regexp-match* pattern message #:match-select values)))

  (test-case "the table of objectives has all that XGBoost has"
    (define names (candidates "objective" #px"Objective candidate: (\\S+)"))
    (check-pred pair? names)
    (for ([name (in-list names)]
          #:unless (regexp-match? #rx"^gpu:|^reg:linear$" name))
      (check-true (hash-has-key? objectives name) name))
    (check-equal? (booster-objective (new-booster (cons '(objective . "reg:linear") quiet)) #:who 'test)
                  "reg:squarederror"))

  (test-case "every objective but those that rank refuses a weight for each query"
    (for* ([objective (in-hash-keys objectives)]
           #:unless (ranks? objective)
           [layout (in-list (list by-query weigh-queries!))]
           [make (in-list (list dmatrix quantile-dmatrix))])
      (with-check-info (['objective objective] ['layout layout] ['make make])
        (define params (params-of objective))
        (define dm (data objective layout #:make make))
        (define problem (row-weights-problem objective))
        (for ([rounds (in-list '(0 2))])
          (check-refused 'read 'train problem (lambda () (train dm #:rounds rounds #:params params))))
        (for ([round (in-list '(0 1 5))])
          (check-refused 'read 'booster-update-one-iter! problem
                         (lambda () (booster-update-one-iter! (new-booster params) round dm)))))))

  (test-case "a given first score makes no difference"
    (for ([(objective score) (in-hash (hash "multi:softprob" "[0.3, 0.3, 0.4]"
                                            "reg:quantileerror" 0.5
                                            "reg:expectileerror" 0.5))])
      (define params `((base_score . ,score) ,@(params-of objective)))
      (define dm (data objective by-query))
      (for ([round (in-list '(0 1))])
        (check-refused 'read 'booster-update-one-iter! (row-weights-problem objective)
                       (lambda () (booster-update-one-iter! (new-booster params) round dm))))))

  (test-case "a trained model refuses data whose weights become those of queries, and goes on"
    (for ([objective (in-list '("multi:softprob" "reg:squarederror" "reg:quantileerror"))])
      (define params (params-of objective))
      (define plain (data objective void))
      (define b (train plain #:rounds 2 #:params params))
      (define before (booster->bytes b))
      (define dm (data objective void))
      (weigh-queries! dm)
      (define problem (row-weights-problem objective))
      (check-refused 'read 'booster-update-one-iter! problem
                     (lambda () (booster-update-one-iter! b 2 dm)))
      (check-refused 'read 'train problem
                     (lambda () (train dm #:from b #:rounds 1 #:params params)))
      (check-equal? (booster->bytes b) before)
      (define weigh-later!
        (training-callback #:after-iteration
                           (lambda (_model round _scores)
                             (when (= round 1)
                               (weigh-queries! plain)))))
      (check-refused 'read 'train problem
                     (lambda ()
                       (train plain #:rounds 4 #:params params #:callbacks (list weigh-later!))))))

  (test-case "an objective that a callback sets is checked too"
    (define dm (data "rank:ndcg" by-query))
    (define set-objective!
      (training-callback #:before-iteration
                         (lambda (model round _scores)
                           (when (= round 1)
                             (booster-set-param! model "objective" "reg:squarederror")))))
    (check-refused 'read 'train (row-weights-problem "reg:squarederror")
                   (lambda ()
                     (train dm #:rounds 3 #:params (params-of "rank:ndcg")
                            #:callbacks (list set-objective!)))))

  (test-case "a fold of cross-validation has the queries of its data"
    (define dm (data "multi:softprob" (list '(6 6 6 6) '(1 2 1 2))))
    (refused read cv ("the objective takes a weight for each row" "objective: \"multi:softprob\"")
             (cv dm #:rounds 2 #:folds 2 #:params (params-of "multi:softprob"))))

  (define (bytes-after! b update! rounds)
    (for ([round (in-range rounds)])
      (update! b round))
    (foreign:booster-serialize-to-bytes b))

  (test-case "each objective takes a weight for each row, or for each query of one, or queries"
    (for* ([objective (in-hash-keys objectives)]
           [make (in-list (list dmatrix quantile-dmatrix))]
           [layout (in-list (list (lambda (dm) (dmatrix-set-weight! dm row-weights))
                                  (lambda (dm) (dmatrix-set-group! dm two-queries))
                                  (list one-row-queries row-weights)))]
           #:unless (and (ranks? objective) (procedure? layout) (eq? make quantile-dmatrix)))
      (with-check-info (['objective objective] ['layout layout] ['make make])
        (define dm (data objective layout #:make make))
        (define params (params-of objective))
        (define (attempt update!)
          (with-handlers ([exn:fail? (lambda (_e) 'refused)])
            (bytes-after! (new-booster params) update! 3)))
        (check-equal? (attempt (lambda (b round) (booster-update-one-iter! b round dm)))
                      (attempt (lambda (b round) (foreign:booster-update-one-iter! b round dm)))))))

  (test-case "ranking takes a weight for each query"
    (for* ([objective (in-hash-keys objectives)]
           #:when (ranks? objective)
           [layout (in-list (list by-query weigh-queries!))]
           [make (in-list (list dmatrix quantile-dmatrix))])
      (define dm (data objective layout #:make make))
      (define params (params-of objective))
      (define (update-directly! b round)
        (foreign:booster-update-one-iter! b round dm))
      (define expected (bytes-after! (new-booster params) update-directly! 3))
      (check-equal? (~> (train dm #:rounds 3 #:params params
                               #:evals (list (cons "same" dm)) #:verbose-eval #f)
                        (predict rows))
                    (~> (bytes->booster expected) (predict rows)))
      (check-pred booster? (train dm #:rounds 0 #:params params))))

  (test-case "gradients of one's own need no weights"
    (define dm (data "multi:softprob" by-query))
    (define params (params-of "multi:softprob"))
    (define gradient (for/list ([i (in-range 72)]) (- (modulo i 5) 2)))
    (define hessian (make-list 72 1))
    (define b (train dm #:rounds 2 #:params params
                     #:objective-fn (lambda (_margins _dm) (values gradient hessian))))
    (define direct (new-booster params))
    (define (floats numbers)
      (list->f32vector (map exact->inexact numbers)))
    (define (train-directly! model round)
      (foreign:booster-train-one-iter! model round dm
                                       (floats gradient)
                                       (floats hessian)))
    (check-equal? (foreign:booster-serialize-to-bytes b) (bytes-after! direct train-directly! 2))
    (check-not-exn (lambda () (booster-train-one-iter! b 2 dm gradient hessian)))
    (check-refused 'read 'booster-update-one-iter! (row-weights-problem "multi:softprob")
                   (lambda () (booster-update-one-iter! b 3 dm))))

  (test-case "without a round, an objective of one's own needs weights for the first score alone"
    (define (first-scores objective dm . params)
      (define b
        (train dm
               #:rounds 0
               #:params (append params (params-of objective))
               #:objective-fn (lambda (margins _dm) (values margins margins))))
      (predict b rows))
    (for ([objective (in-hash-keys objectives)])
      (with-check-info (['objective objective])
        (define dm (data objective by-query))
        (define plain (data objective void))
        (define given '(base_score . 0.5))
        (check-equal? (first-scores objective dm given) (first-scores objective plain given))
        (if (or (ranks? objective) (member objective '("survival:aft" "survival:cox")))
            (check-equal? (first-scores objective dm) (first-scores objective plain))
            (check-refused 'read 'train (row-weights-problem objective)
                           (lambda () (first-scores objective dm)))))))

  (define (score b dm)
    (booster-eval-one-iter b 0 (list (cons "valid" dm))))

  ;; What XGBoost takes the weights of a query for.
  (define query-metrics '("auc" "aucpr" "cox-nloglik" "map" "map@2" "map-" "ndcg" "ndcg@3-" "pre@2"))

  (define row-metrics
    '("rmse" "rmsle" "mae" "mape" "mphe" "logloss" "error" "error@0.3" "poisson-nloglik"
      "gamma-nloglik" "gamma-deviance" "tweedie-nloglik@1.3" "ams@0.5" "merror" "mlogloss"
      "normal-nloglik" "quantile" "expectile" "aft-nloglik" "interval-regression-accuracy"))

  (define (metric-problem argument metric)
    (list (string-append argument " has a weight for each query, and the metric " metric
                         " takes one for each row")
          "evaluation set: \"valid\""))

  (test-case "a metric for rows refuses a weight for each query, as XGBoost does"
    (define plain (data "reg:squarederror" void))
    (define dm (data "reg:squarederror" by-query))
    (for ([metric (in-list row-metrics)])
      (define b
        (train plain #:rounds 1 #:eval-metric metric
               #:params `((quantile_alpha . 0.5) (expectile_alpha . 0.5) ,@quiet)))
      (check-refused 'read 'booster-eval-one-iter (metric-problem "evals" metric)
                     (lambda () (score b dm)))
      (check-refused 'read 'train (metric-problem "#:evals" metric)
                     (lambda ()
                       (train plain #:from b #:rounds 1 #:params quiet
                              #:evals (list (cons "valid" dm)) #:verbose-eval #f)))))

  (test-case "the other metrics score it"
    (define plain (data "rank:map" void))
    (define dm (data "rank:map" by-query))
    (for ([metric (in-list query-metrics)])
      (define b
        (train plain #:rounds 1 #:eval-metric metric
               #:params (cons '(objective . "reg:logistic") quiet)))
      (check-regexp-match (regexp (string-append "valid-" (regexp-quote metric) ":[0-9]"))
                          (score b dm))))

  (test-case "a ranking metric refuses a weight for each row, scored before or not"
    (define labels (classes 2))
    (for ([metric (in-list '("ndcg" "ndcg@3" "map" "pre@2"))])
      (define b (train (dmatrix rows #:labels labels) #:rounds 1 #:params quiet #:eval-metric metric))
      (define dm (dmatrix rows #:labels labels))
      (define before (score b dm))
      (dmatrix-set-weight! dm row-weights)
      (for ([weighed (in-list (list dm (dmatrix rows #:labels labels #:weights row-weights)))])
        (check-refused 'read 'booster-eval-one-iter
                       (list (format "evals has 24 weights and 1 query, and the metric ~a takes" metric)
                             "evaluation set: \"valid\"")
                       (lambda () (score b weighed))))
      (check-equal? (score b (dmatrix rows #:labels labels)) before)))

  (test-case "the metric of each objective is known before it is in the configuration"
    (for ([objective (in-hash-keys objectives)])
      (define dm (data objective void))
      (define b (train dm #:rounds 1 #:params (params-of objective)))
      (define known (traits-metrics (booster-traits b #:who 'test)))
      (define scored
        (for/list ([name (in-hash-keys (parse-eval-line (score b dm)))])
          (string-trim name "valid-" #:right? #f)))
      (define (family name)
        (car (string-split name "@")))
      (check-equal? (map family known) (map family scored) objective)))

  (test-case "the program goes on"
    (define body
      `((require (file ,(path->string main-file)))
        (define X ',rows)
        (define dm (dmatrix X #:labels ',(classes 3) #:group '(12 12) #:weights '(1 2)))
        (define params '((objective . "multi:softprob") (num_class . 3) (verbosity . 0)))
        (with-handlers ([exn:fail? (lambda (e) (display (exn-message e)))])
          (train dm #:rounds 1 #:params params))
        (display "\nthe end")))
    (define (run dir)
      (define program (build-path dir "weigh.rkt"))
      (apply write-program! program body)
      (define printed (open-output-string))
      (define ended?
        (parameterize ([current-output-port printed]
                       [current-error-port printed])
          (system* (find-exe) program)))
      (values ended? (get-output-string printed)))
    (define-values (ended? printed) (call-with-temporary-directory run))
    (check-true ended?)
    (check-regexp-match #rx"^train: the objective takes a weight for each row.*the end$" printed)))
