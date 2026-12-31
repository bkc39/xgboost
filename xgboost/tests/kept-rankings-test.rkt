#lang racket/base

;; What XGBoost keeps of the queries and labels of a DMatrix that it ranked, and does not
;; compute again when they change.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in compiler/find-exe find-exe)
           (only-in ffi/vector list->u32vector)
           (only-in racket/list append* make-list)
           (only-in racket/match match-define)
           racket/runtime-path
           (only-in racket/system system*)
           rackunit
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-eval-one-iter
                               booster-serialize-to-bytes
                               booster-update-one-iter!
                               dmatrix-set-uint-info!))
           "../main.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!)
           "refusal.rkt")

  (define-runtime-path main-file "../main.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))
  (define sides (for/list ([i (in-range 24)]) (modulo (quotient (* 5 i) 3) 2)))
  (define grades (for/list ([i (in-range 24)]) (modulo (* 5 i) 7)))
  (define times
    (for/list ([i (in-range 24)]) (* (if (zero? (modulo i 3)) -1 1) (add1 (modulo (* 7 i) 25)))))
  (define quiet '((verbosity . 0) (nthread . 1) (max_depth . 2)))

  (define two '(12 12))
  (define six '(4 4 4 4 4 4))

  (define (new-booster . params)
    (define b (booster))
    (booster-set-params! b (append params quiet))
    b)

  (define (data labels #:group [sizes #f] #:weights [weights #f] #:rows [n 24])
    (dmatrix (for/list ([row (in-list rows)] [_ (in-range n)]) row)
             #:labels labels #:group sizes #:weights weights))

  (define (scoring metric)
    (train (data grades) #:rounds 1 #:params quiet #:eval-metric metric))

  (define (score b dm)
    (booster-eval-one-iter b 1 (list (cons "valid" dm))))

  (define (direct-score metric dm)
    (foreign:booster-eval-one-iter (scoring metric) 1 (list (cons "valid" dm))))

  (define (set-qid! dm sizes)
    (define ids
      (for/list ([size (in-list sizes)]
                 [id (in-naturals)])
        (make-list size id)))
    (foreign:dmatrix-set-uint-info! dm "qid" (list->u32vector (append* ids))))

  (define (metric-problem argument metric)
    (list (format "~a has other queries or labels than when the metric ~a scored it first, and"
                  argument metric)
          "make a new DMatrix"
          "evaluation set: \"valid\""))

  (define order-problem
    (list "has labels in another order of size than when a Cox metric or objective used it first"
          "make a new DMatrix"))

  (define (rounds-problem objective)
    (list (format "the data has other queries, labels or weights than in the last round, and the ~a"
                  (format "objective ~a would go by the old ones" objective))
          "make a new DMatrix"))

  (define places-problem
    '("the data has more rows, or a longer query, than that of the first round"
      "train on the largest first"))

  (define (query-weights sizes)
    (for/list ([i (in-range (length sizes))]) (add1 i)))

  (test-case "a ranking metric refuses the queries that a scored DMatrix gets, and takes the old"
    (for* ([metric (in-list '("ndcg" "ndcg@2" "map" "map@3-" "pre" "pre@2"))]
           [change (in-list (list (cons two six) (cons six two)))]
           [weigh? (in-list '(#f #t))]
           [group! (in-list (list dmatrix-set-group! set-qid!))])
      (match-define (cons before after) change)
      (with-check-info (['metric metric] ['change change] ['weigh? weigh?] ['group! group!])
        (define (weights sizes)
          (and weigh? (query-weights sizes)))
        (define b (scoring metric))
        (define dm (data sides #:group before #:weights (weights before)))
        (define (regroup! sizes)
          (group! dm sizes)
          (when weigh?
            (dmatrix-set-weight! dm (weights sizes))))
        (define old-score (score b dm))
        (regroup! after)
        (define kind (car (regexp-match #rx"^[a-z]+" metric)))
        (check-refused 'read 'booster-eval-one-iter (metric-problem "evals" kind)
                       (lambda () (score b dm)))
        (define copy (data sides #:group after #:weights (weights after)))
        (check-equal? (score b copy) (direct-score metric copy))
        (check-equal? (score (scoring metric) dm) (direct-score metric copy))
        (regroup! before)
        (check-equal? (score b dm) old-score))))

  ;; change!: what makes the DMatrix the data of `labels`, `sizes` and `weights`.
  (define (check-same metric change!
                      #:labels [labels sides]
                      #:group [sizes two]
                      #:weights [weights #f])
    (define dm (data sides #:group two))
    (define b (scoring metric))
    (score b dm)
    (change! dm)
    (define copy (data labels #:group sizes #:weights weights))
    (check-equal? (score b dm) (direct-score metric copy)))

  (test-case "a ranking metric takes what is right with what it keeps"
    (define (reverse-queries labels)
      (for/list ([i (in-range 24)]) (list-ref labels (if (< i 12) (- 11 i) (- 35 i)))))
    (define others (for/list ([side (in-list sides)] [i (in-naturals)]) (if (< i 5) 1 side)))
    (check-not-equal? others sides)
    (for ([metric (in-list '("ndcg" "ndcg@2" "map" "pre@2"))])
      (check-same metric (lambda (dm) (dmatrix-set-group! dm two)))
      (check-same metric (lambda (dm) (set-qid! dm two)))
      (check-same metric (lambda (dm) (dmatrix-set-label! dm sides)))
      (check-same metric (lambda (dm) (dmatrix-set-weight! dm '(1 3))) #:weights '(1 3))
      (check-same metric
                  (lambda (dm) (dmatrix-set-label! dm (reverse-queries sides)))
                  #:labels (reverse-queries sides)))
    (for ([metric (in-list '("map" "pre@2"))])
      (check-same metric (lambda (dm) (dmatrix-set-label! dm others)) #:labels others)))

  (test-case "changes before the first score, or of a metric that keeps nothing, are taken"
    (for ([metric (in-list '("ndcg" "map" "pre" "auc" "aucpr"))])
      (define dm (data sides #:group six))
      (dmatrix-set-group! dm two)
      (check-equal? (score (scoring metric) dm) (direct-score metric (data sides #:group two))))
    (for ([metric (in-list '("auc" "aucpr"))])
      (check-same metric (lambda (dm) (dmatrix-set-group! dm six)) #:group six))
    (define dm (data grades))
    (define b (scoring "rmse"))
    (score b dm)
    (dmatrix-set-label! dm times)
    (dmatrix-set-group! dm six)
    (check-equal? (score b dm) (direct-score "rmse" (data times #:group six))))

  (test-case "ndcg refuses other labels, and a set that XGBoost refused was not ranked"
    (define dm (data sides #:group two))
    (define b (scoring "ndcg"))
    (score b dm)
    (dmatrix-set-label! dm grades)
    (check-refused 'read 'booster-eval-one-iter (metric-problem "evals" "ndcg")
                   (lambda () (score b dm)))
    (define negative (data times #:group two))
    (check-exn #rx"FFI call failed" (lambda () (score b negative)))
    (dmatrix-set-label! negative sides)
    (dmatrix-set-group! negative six)
    (check-equal? (score b negative) (direct-score "ndcg" (data sides #:group six))))

  ;; Two of each query are the same as in `grades`, and best.
  (define worse (for/list ([grade (in-list grades)]) (if (< grade 5) 0 grade)))

  (test-case "ndcg@2 takes other labels after the best two of each query"
    (define (relabeled b before after)
      (define dm (data before #:group two))
      (score b dm)
      (dmatrix-set-label! dm after)
      dm)
    (for ([metric (in-list '("ndcg@2" ("ndcg@2" "ndcg@1")))])
      (define b (scoring metric))
      (check-equal? (score b (relabeled b grades worse))
                    (direct-score metric (data worse #:group two))))
    (for ([metric (in-list '("ndcg@2" ("ndcg@1" "ndcg") ("ndcg@2" "ndcg@12")))]
          [after (in-list (list sides worse worse))])
      (define b (scoring metric))
      (define dm (relabeled b grades after))
      (check-refused 'read 'booster-eval-one-iter (metric-problem "evals" "ndcg")
                     (lambda () (score b dm)))))

  (test-case "a metric that a model gets later has kept nothing"
    (define dm (data sides #:group two))
    (define b (scoring "map"))
    (score b dm)
    (define plain (scoring "rmse"))
    (score plain dm)
    (dmatrix-set-group! dm six)
    (booster-set-param! plain "eval_metric" "ndcg")
    (define ndcg (cadr (regexp-match #rx"valid-(ndcg.*)" (score plain dm))))
    (check-regexp-match (regexp-quote ndcg) (direct-score "ndcg" (data sides #:group six))))

  (test-case "training refuses a set that a callback, a metric or an objective regroups"
    (for ([when-to (in-list '(callback metric))])
      (define dtrain (data sides #:group two))
      (define valid (data sides #:group two))
      (define regroup!
        (training-callback #:after-iteration
                           (lambda (_model _round _scores) (dmatrix-set-group! valid six))))
      (define (regroup-and-score _predictions dm)
        (dmatrix-set-group! dm six)
        '("zero" . 0))
      (check-refused 'read 'train (metric-problem "#:evals" "ndcg")
                     (lambda ()
                       (train dtrain
                              #:rounds 3
                              #:params (cons '(objective . "rank:ndcg") quiet)
                              #:evals (list (cons "valid" valid))
                              #:verbose-eval #f
                              #:callbacks (if (eq? when-to 'callback) (list regroup!) '())
                              #:metric-fn (and (eq? when-to 'metric) regroup-and-score))))))

  (test-case "a Cox metric or objective refuses labels in another order, whatever the model"
    (define others (reverse times))
    (define cox '(objective . "survival:cox"))
    (define (use-metric! dm)
      (score (scoring "cox-nloglik") dm))
    (define (use-objective! dm)
      (booster-update-one-iter! (new-booster cox) 0 dm))
    (for ([first-use! (in-list (list use-metric! use-objective!))])
      (define dm (data times))
      (first-use! dm)
      (dmatrix-set-label! dm others)
      (check-refused 'read 'booster-eval-one-iter (cons "evals" order-problem)
                     (lambda () (use-metric! dm)))
      (check-refused 'read 'booster-update-one-iter! (cons "the data" order-problem)
                     (lambda () (use-objective! dm)))
      (check-refused 'read 'train (cons "the data" order-problem)
                     (lambda () (train dm #:rounds 1 #:params (cons cox quiet))))
      (check-equal? (score (scoring "rmse") dm) (direct-score "rmse" (data others)))
      (dmatrix-set-label! dm times)
      (check-equal? (use-metric! dm) (direct-score "cox-nloglik" (data times)))))

  (test-case "a Cox metric takes labels in the same order of size, or censored otherwise"
    (define (taken labels)
      (define dm (data times))
      (define b (scoring "cox-nloglik"))
      (score b dm)
      (dmatrix-set-label! dm labels)
      (check-equal? (score b dm) (direct-score "cox-nloglik" (data labels))))
    (taken (map (lambda (time) (* 3 time)) times))
    (taken (map abs times))
    (taken (map (lambda (time) (- time)) times)))

  (define (bytes-after b steps #:update! update!)
    (for ([step (in-list steps)]
          [round (in-naturals)])
      (update! b round (step)))
    (foreign:booster-serialize-to-bytes b))

  ;; steps: each gives the DMatrix of its round; copies: each a new one of the same data.
  (define (check-trains params steps copies)
    (check-equal? (bytes-after (apply new-booster params) steps #:update! booster-update-one-iter!)
                  (bytes-after (apply new-booster params) copies
                               #:update! foreign:booster-update-one-iter!)))

  (define ((changed dm change!))
    (change! dm)
    dm)

  (test-case "a ranking objective refuses other queries, labels or weights than in the last round"
    (for* ([objective (in-list '("rank:ndcg" "rank:map" "rank:pairwise"))]
           [change! (in-list (list (lambda (dm)
                                     (dmatrix-set-group! dm six)
                                     (dmatrix-set-weight! dm (query-weights six)))
                                   (lambda (dm) (dmatrix-set-weight! dm '(1 7)))))])
      (define params (cons (cons 'objective objective) quiet))
      (define dm (data sides #:group two #:weights '(1 2)))
      (define b (train dm #:rounds 2 #:params params))
      (define before (booster->bytes b))
      (change! dm)
      (check-refused 'read 'booster-update-one-iter! (rounds-problem objective)
                     (lambda () (booster-update-one-iter! b 2 dm)))
      (check-equal? (booster->bytes b) before)
      (check-refused 'read 'train (rounds-problem objective)
                     (lambda ()
                       (define valid (data sides #:group two #:weights '(1 2)))
                       (train valid
                              #:rounds 2
                              #:params params
                              #:callbacks (list (training-callback
                                                 #:after-iteration
                                                 (lambda (_model _round _scores) (change! valid)))))))
      (check-pred booster? (train dm #:rounds 1 #:params params)))
    (define dm (data sides #:group two))
    (define b (new-booster '(objective . "rank:ndcg")))
    (booster-update-one-iter! b 0 dm)
    (dmatrix-set-label! dm grades)
    (check-refused 'read 'booster-update-one-iter! (rounds-problem "rank:ndcg")
                   (lambda () (booster-update-one-iter! b 1 dm))))

  (test-case "a ranking objective takes what is right with what it keeps"
    (define same (data grades #:group two #:weights '(1 2)))
    (define (copy #:labels [labels grades] #:group [sizes two] #:weights [weights '(1 2)])
      (lambda () (data labels #:group sizes #:weights weights)))
    (define (check-change objective change! changed-copy . params)
      (define dm (data grades #:group two #:weights '(1 2)))
      (check-trains (cons (cons 'objective objective) params)
                    (list (lambda () dm) (changed dm change!))
                    (list (copy) changed-copy)))
    (for ([objective (in-list '("rank:ndcg" "rank:pairwise"))])
      (check-change objective void (copy))
      (check-change objective (lambda (dm) (dmatrix-set-group! dm two)) (copy))
      (check-change objective
                    (lambda (dm) (dmatrix-set-weight! dm '(2 1)))
                    (copy #:weights '(2 1)))
      ;; It keeps those of the last DMatrix alone.
      (define dm (data grades #:group two #:weights '(1 2)))
      (check-trains (list (cons 'objective objective))
                    (list (lambda () dm)
                          (lambda () same)
                          (lambda ()
                            (dmatrix-set-group! dm six)
                            (dmatrix-set-weight! dm (query-weights six))
                            dm))
                    (list (copy) (copy) (copy #:group six #:weights (query-weights six)))))
    (check-change "rank:pairwise" (lambda (dm) (dmatrix-set-label! dm sides)) (copy #:labels sides))
    (check-change "rank:ndcg" (lambda (dm) (dmatrix-set-label! dm worse)) (copy #:labels worse)
                  '(lambdarank_num_pair_per_sample . 2)))

  (test-case "batches that are freed train as those that are kept"
    (define params '(objective . "rank:ndcg"))
    (define (batch round)
      (define n (list-ref '(12 24 8) (modulo round 3)))
      (data (for/list ([i (in-range n)]) (modulo (+ round i) 3)) #:rows n
            #:group (make-list (quotient n 4) 4)))
    (define ((train-on keep!) b round make)
      (define dm (make))
      (booster-update-one-iter! b round dm)
      (if keep!
          (keep! dm)
          (when (zero? (modulo round 5))
            (collect-garbage))))
    (define kept (make-hasheq))
    (define (keep! dm)
      (hash-set! kept dm #t))
    (define steps (for/list ([round (in-range 40)]) (lambda () (lambda () (batch round)))))
    (check-equal? (bytes-after (new-booster params) steps #:update! (train-on #f))
                  (bytes-after (new-booster params) steps #:update! (train-on keep!))))

  (define unbiased '((lambdarank_unbiased . 1)))
  (define (batch n size)
    (data (for/list ([i (in-range n)]) (modulo i 2))
          #:rows n
          #:group (make-list (quotient n size) size)))

  (test-case "lambdarank_unbiased has room for the first round's rows and queries"
    (for* ([objective (in-list '("rank:ndcg" "rank:map" "rank:pairwise"))]
           [pairs (in-list '(() ((lambdarank_pair_method . "mean"))
                                ((lambdarank_num_pair_per_sample . 6))))])
      (define params (append (list (cons 'objective objective)) unbiased pairs))
      (with-check-info (['params params])
        (define b (apply new-booster params))
        (booster-update-one-iter! b 0 (batch 12 4))
        (define before (foreign:booster-serialize-to-bytes b))
        (check-refused 'read 'booster-update-one-iter! places-problem
                       (lambda () (booster-update-one-iter! b 1 (batch 24 4))))
        (check-equal? (foreign:booster-serialize-to-bytes b) before)
        (define batches (list (batch 24 12) (batch 12 4) (batch 24 8) (batch 24 12)))
        (define steps
          (for/list ([dm (in-list batches)]) (lambda () dm)))
        (check-trains params steps steps)))
    (define (check-second-round params change! dm)
      (define b (apply new-booster '(objective . "rank:ndcg") (append unbiased params)))
      (booster-update-one-iter! b 0 dm)
      (change! b)
      (check-refused 'read 'booster-update-one-iter! places-problem
                     (lambda () (booster-update-one-iter! b 1 (batch 24 12)))))
    (check-second-round '((lambdarank_pair_method . "mean")) void (batch 24 4))
    (check-second-round '((lambdarank_num_pair_per_sample . 2))
                        (lambda (b) (booster-set-param! b "lambdarank_num_pair_per_sample" 6))
                        (batch 24 12)))

  (define (run . body)
    (define (run-in dir)
      (define program (build-path dir "rank.rkt"))
      (apply write-program! program
             `(require (file ,(path->string main-file)))
             `(define params ;; noqa
                '((objective . "rank:ndcg") ,@quiet))
             `(define (ranked n sizes weights) ;; noqa
                (dmatrix (for/list ([i (in-range n)]) (list i (modulo (* 7 i) 5)))
                         #:labels (for/list ([i (in-range n)]) (modulo i 2))
                         #:group sizes
                         #:weights weights))
             body)
      (define printed (open-output-string))
      (define ended?
        (parameterize ([current-output-port printed]
                       [current-error-port printed])
          (system* (find-exe) program)))
      (values ended? (get-output-string printed)))
    (call-with-temporary-directory run-in))

  (test-case "the program goes on after what would end it"
    (define-values (ended? printed)
      (run '(define dm (ranked 24 '(4 4 4 4 4 4) '(1 2 3 4 5 6)))
           '(define (attempt thunk)
              (with-handlers ([exn:fail? (lambda (e) (displayln (exn-message e)))])
                (thunk)))
           '(define b (train dm #:rounds 1 #:params params))
           '(define (evaluate)
              (booster-eval-one-iter b 0 (list (cons "valid" dm))))
           '(void (evaluate))
           '(dmatrix-set-group! dm '(12 12))
           '(dmatrix-set-weight! dm '(1 2))
           '(attempt evaluate)
           '(define unbiased-params (cons '(lambdarank_unbiased . 1) params))
           '(define ranker (train (ranked 12 '(4 4 4) #f) #:rounds 1 #:params unbiased-params))
           '(attempt (lambda () (booster-update-one-iter! ranker 1 (ranked 24 '(12 12) #f))))
           '(display "the end")))
    (check-true ended? printed)
    (check-regexp-match
     #rx"^booster-eval-one-iter: evals has other.*\nbooster-update-.*more rows.*the end$"
     printed)))
