#lang racket/base

;; Updates of the trees of a model, with a process_type of "update".

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector list->f32vector)
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign: "../foreign.rkt")
           "../main.rkt"
           (only-in "estimator-data.rkt" X numbers)
           "refusal.rkt")

  (define n (length numbers))
  (define one (dmatrix X #:labels numbers))
  (define two (dmatrix X #:labels (for/list ([y (in-list numbers)]) (list y (- y)))))
  (define three (dmatrix X #:labels (for/list ([i (in-range n)]) (modulo i 3))))

  (define quiet '((verbosity . 0)))
  (define refresh '((process_type . "update") (updater . "refresh")))

  (define (fit data #:rounds [rounds 3] . params)
    (train data #:rounds rounds #:max-depth 2 #:params (append params quiet)))

  (define (other-labels data)
    (define labels (dmatrix-label data))
    (dmatrix X #:labels (reverse labels)))

  (define (trees b)
    (~> b booster-dump length))

  (define (set-all! b params)
    (for ([param (in-list params)])
      (booster-set-param! b (car param) (cdr param))))

  (define (reread b)
    (model-bytes->booster (booster->model-bytes b)))

  (define kinds
    `(("one tree a round" ,one)
      ("a forest" ,one (num_parallel_tree . 3) (subsample . 0.8))
      ("two labels" ,two)
      ("a forest for two labels" ,two (num_parallel_tree . 2) (subsample . 0.8))
      ("three classes" ,three (objective . "multi:softprob") (num_class . 3))
      ("dart without dropped trees" ,one (booster . "dart"))))

  (test-case "a refresh takes the rounds of a model of any kind, one at a time"
    (for ([entry (in-list kinds)])
      (match-define (list* kind data params) entry)
      (with-check-info (['kind kind])
        (define model (apply fit data params))
        (define others (other-labels data))
        (define before (predict model X))
        (define continued (train others #:rounds 3 #:from model #:params refresh))
        (check-equal? (trees continued) (trees model))
        (check-equal? (booster-boosted-rounds continued) 3)
        (check-not-equal? (predict continued X) before)
        (define by-step (bytes->booster (booster->bytes model)))
        (set-all! by-step refresh)
        (check-equal? (booster-boosted-rounds by-step) 0)
        (for ([round (in-range 3)])
          (booster-update-one-iter! by-step round others))
        (check-equal? (predict by-step X) (predict continued X))
        (check-exn #rx"^booster-update-one-iter!: .*No more tree left"
                   (lambda () (booster-update-one-iter! by-step 3 others)))
        (check-equal? (predict model X) before))))

  (test-case "a prune takes every split that gains too little"
    (define model (fit one))
    (define pruned
      (train one #:rounds 3 #:from model
             #:params '((process_type . "update") (updater . "prune") (gamma . 1e20))))
    (check-equal? (trees pruned) 3)
    (check-true (apply = (predict pruned X)))
    (check-false (apply = (predict model X))))

  (define (refused-update pattern b)
    (define bytes (booster->bytes b))
    (define before (predict b X))
    (for ([update! (in-list (list (lambda () (booster-set-param! b 'process_type "update"))
                                  (lambda () (train one #:rounds 1 #:from b #:params refresh))))]
          [who (in-list '("booster-set-param!" "train"))])
      (check-refused 'read who (list "XGBoost cannot update the model" pattern) update!))
    (check-equal? (booster->bytes b) bytes)
    (check-equal? (predict b X) before)
    (check-equal? (predict b one) before))

  (test-case "an update that XGBoost cannot make leaves the model and its next rounds as they were"
    (define (dropping)
      (fit one '(booster . "dart") '(rate_drop . 0.5) '(one_drop . 1)))
    (define model (dropping))
    (refused-update "dart gave its trees weights" model)
    (define untried (dropping))
    (define ones (make-list n 1))
    (define gradient (for/list ([i (in-range n)]) (- (modulo i 3) 1)))
    (for ([b (in-list (list model untried))])
      (booster-train-one-iter! b 3 one gradient ones))
    (check-equal? (predict model X) (predict untried X)))

  (test-case "a refresh of trees with several outputs is an error, with or without multi_strategy"
    (define several "a tree gives several outputs (multi_strategy is multi_output_tree)")
    (define vectors '(multi_strategy . "multi_output_tree"))
    (define model (fit two #:rounds 2 vectors))
    (for ([b (in-list (list model (reread model)))]
          [params (in-list (list '() (list vectors)))])
      (refused read train ("XGBoost cannot update the model" several)
               (train two #:rounds 1 #:from b #:params (append params refresh))))
    (define scalar (fit two #:rounds 2))
    (refused read train (several)
             (train two #:rounds 1 #:from scalar #:params (cons vectors refresh)))
    (check-equal? (booster-boosted-rounds (train one #:rounds 3 #:from (fit one vectors)
                                                 #:params refresh))
                  3))

  ;; `model` with the first `rounds` of an update on `data`.
  (define (begun model data rounds)
    (define b (bytes->booster (booster->bytes model)))
    (booster-set-params! b refresh)
    (for ([round (in-range rounds)])
      (booster-update-one-iter! b round data))
    b)

  (define (go-on! b data first-round)
    (for ([round (in-range first-round 3)])
      (booster-update-one-iter! b round data)))

  (test-case "the trees to update are of rounds as they were"
    (define model (fit three '(objective . "multi:softprob") '(num_class . 3)))
    (define others (other-labels three))
    (define refreshed (train others #:rounds 3 #:from model #:params refresh))
    (define outputs "the parameters give another number of outputs than the model has")
    (define forests "the parameters give a round other trees than those to update")
    (for ([rounds (in-range 3)])
      (define b (begun model others rounds))
      (define bytes (booster->bytes b))
      (for* ([param (in-list '((num_class . 2) (num_class . 4) (objective . "reg:squarederror")))]
             [params (in-list (list (list param) (cons param refresh)))])
        (refused read booster-set-params! (outputs) (booster-set-params! b params)))
      (refused read booster-set-param! ("the rounds of the model are of another kind of booster")
               (booster-set-param! b 'booster "gblinear"))
      (when (zero? rounds)
        (refused read booster-set-param!
                 (forests "1 for each of 3 outputs" "2 for each of 3 outputs")
                 (booster-set-param! b 'num_parallel_tree 2)))
      (refused read booster-set-param! (forests "1 for all 3 outputs")
               (booster-set-param! b 'multi_strategy "multi_output_tree"))
      (check-exn #rx"^booster-set-param!: .*(outputs of the model)"
                 (lambda () (foreign:booster-set-param! b "num_class" "4")))
      (check-equal? (booster->bytes b) bytes)
      (booster-set-params! b (append '((num_class . 3) (num_parallel_tree . 1) (booster . "gbtree"))
                                     refresh))
      (go-on! b others rounds)
      (check-equal? (predict b X) (predict refreshed X))))

  (test-case "an update needs its updater in each change of the parameters"
    (define model (fit one))
    (define others (other-labels one))
    (define b (begun model others 1))
    (for ([params (in-list '(((eta . 0.1)) ((tree_method . "hist"))))])
      (booster-set-params! b params)
      (refused read booster-update-one-iter! ("an update of trees needs the updater refresh or prune")
               (booster-update-one-iter! b 1 others)))
    (refused read booster-train-one-iter! ("an update of trees needs the updater refresh or prune")
             (booster-train-one-iter! b 1 others (make-list n 1) (make-list n 1)))
    (booster-set-params! b '((eta . 0.3) (updater . "refresh,prune")))
    (booster-set-params! b '())
    (go-on! b others 1)
    (check-equal? (booster-boosted-rounds b) 3)
    (check-equal? (predict b X) (predict (train others #:rounds 3 #:from model #:params refresh) X)))

  (test-case "an update goes on after rounds that add trees, unless these are of other kinds"
    (define others (other-labels one))
    (define new-trees '((process_type . "default") (updater . "grow_quantile_histmaker")))
    (define b (begun (fit one) others 1))
    (booster-set-params! b new-trees)
    (booster-update-one-iter! b 1 others)
    (booster-set-params! b refresh)
    (booster-update-one-iter! b 2 others)
    (check-equal? (booster-boosted-rounds b) 3)
    (check-exn #rx"No more tree left" (lambda () (booster-update-one-iter! b 3 others)))
    (booster-set-params! b new-trees)
    (booster-update-one-iter! b 3 others)
    (check-equal? (booster-boosted-rounds b) 4)
    (define early (begun (fit one) others 0))
    (booster-set-params! early (cons '(num_parallel_tree . 2) new-trees))
    (booster-update-one-iter! early 0 others)
    (refused read booster-set-params!
             ("the rounds after the last update have another number of trees than the ones to update")
             (booster-set-params! early refresh))
    (booster-update-one-iter! early 1 others)
    (check-equal? (trees early) 4)
    (define again (reread early))
    (booster-set-params! again refresh)
    (go-on! again others 1)
    (check-equal? (trees again) 4))

  ;; XGBoost takes the trees of a round, and then finds that `refresh` takes no constraints.
  (define monotone (cons '(monotone_constraints . "(1)") refresh))

  (test-case "after a round of an update that failed, a model trains again once it is loaded"
    (define others (other-labels one))
    (define ones (make-list n 1))
    (define floats (list->f32vector (make-list n 1.0)))
    (define lost '("a round that updates trees failed before" "load it again"))
    (define (refuses-rounds b)
      (for ([params (in-list (list '() refresh '((process_type . "default"))))])
        (booster-set-params! b params)
        (for ([(who train!)
               (in-hash
                (hash 'booster-update-one-iter!
                      (list (lambda () (booster-update-one-iter! b 1 others))
                            (lambda () (foreign:booster-update-one-iter! b 1 others)))
                      'booster-train-one-iter!
                      (list (lambda () (booster-train-one-iter! b 1 others ones ones))
                            (lambda ()
                              (foreign:booster-train-one-iter! b 1 others floats floats)))))]
              #:when #t
              [round! (in-list train!)])
          (check-refused 'read who lost round!))))
    (define (failed fail!)
      (define b (begun (fit one) others 1))
      (define before (predict b X))
      (booster-set-params! b monotone)
      (fail! b)
      (refuses-rounds b)
      (check-equal? (predict b X) before)
      b)
    (define (fail-round! b)
      (check-exn #rx"Monotonic constraint"
                 (lambda () (booster-update-one-iter! b 1 others))))
    (define (fail-with-gradients! b)
      (check-exn #rx"Monotonic constraint"
                 (lambda () (booster-train-one-iter! b 1 others ones ones))))
    (define (trains-again b)
      (booster-set-params! b '((process_type . "default") (monotone_constraints . "(0)")))
      (booster-update-one-iter! b 1 others)
      (check-equal? (booster-boosted-rounds b) 2)
      (booster-set-params! b refresh)
      (go-on! b others 1)
      (check-equal? (booster-boosted-rounds b) 2))
    (define model (fit one))
    (for ([fail! (in-list (list fail-round! fail-with-gradients!))]
          [renew! (in-list (list booster-reset!
                                 (lambda (b)
                                   (foreign:booster-unserialize-from-bytes!
                                    b
                                    (foreign:booster-serialize-to-bytes b)))))])
      (define b (failed fail!))
      (renew! b)
      (trains-again b))
    (define reloaded (failed fail-round!))
    (foreign:booster-load-model-from-bytes! reloaded (booster->model-bytes model))
    (check-equal? (predict reloaded X) (predict model X))
    (booster-set-params! reloaded (cons '(monotone_constraints . "(0)") refresh))
    (go-on! reloaded others 0)
    (check-equal? (predict reloaded X)
                  (predict (train others #:rounds 3 #:from model #:params refresh) X)))

  ;; The predictions and the score of `b` for `data`, which it has used, are those of its copy.
  (define (check-as-copy b data)
    (define copy (reread b))
    (define unused (dmatrix X #:labels (dmatrix-label data)))
    (check-equal? (predict b data) (predict copy unused))
    (check-equal? (booster-eval-one-iter b 0 (list (cons "used" data)))
                  (booster-eval-one-iter copy 0 (list (cons "used" unused)))))

  ;; XGBoost tells what it keeps by the number of rounds, which is the old one after the third.
  (test-case "in an update, a matrix used before it has the predictions of the trees"
    (define updates
      (list refresh
            '((process_type . "update") (updater . "prune") (gamma . 1e20))
            '((process_type . "update") (updater . "refresh,prune") (gamma . 3.0))))
    (for* ([entry (in-list kinds)]
           [update (in-list updates)]
           [custom? (in-list '(#f #t))]
           [first-check (in-list '(0 2 3))])
      (match-define (list* kind data params) entry)
      (with-check-info (['kind kind] ['update update] ['custom? custom?] ['from first-check])
        (define used (dmatrix X #:labels (dmatrix-label data)))
        (define others (other-labels data))
        (define b (apply fit used params))
        (define gradient
          (for*/list ([y (in-list numbers)] [output (in-range (if (eq? data two) 2 1))])
            (- y output)))
        (predict b others)
        (check-as-copy b used)
        (booster-set-params! b update)
        (define later
          (append refresh '((process_type . "default") (updater . "grow_quantile_histmaker"))))
        (for ([round (in-range 5)])
          (when (= round 3)
            (booster-set-params! b later))
          (if (and custom? (not (eq? data three)))
              (booster-train-one-iter! b round others gradient (map (lambda (_) 1.0) gradient))
              (booster-update-one-iter! b round others))
          (when (>= round first-check)
            (check-as-copy b used)
            (check-as-copy b others))))))

  (test-case "a round after an update has the gradients of the updated trees"
    (define others (other-labels one))
    (define used (dmatrix X #:labels numbers))
    (define b (fit used))
    (predict b used)
    (booster-set-params! b refresh)
    (go-on! b others 0)
    (define copy (reread b))
    (define new-trees
      '((process_type . "default") (updater . "grow_quantile_histmaker") (max_depth . 2)))
    (for ([(booster data) (in-parallel (list b copy)
                                       (list used (dmatrix X #:labels numbers)))])
      (booster-set-params! booster new-trees)
      (booster-update-one-iter! booster 3 data))
    (for ([x (in-list (predict b X))] [y (in-list (predict copy X))])
      (check-= x y 1e-4)))

  (test-case "a parameter that XGBoost refuses leaves an update as it was"
    (define model (fit one))
    (define others (other-labels one))
    (define refreshed (predict (train others #:rounds 3 #:from model #:params refresh) X))
    (define (refuse! b)
      (for ([param (in-list '((process_type . "other") (multi_strategy . "other")))])
        (check-exn #rx"^booster-set-param!: "
                   (lambda () (booster-set-param! b (car param) (cdr param))))))
    (for ([rounds (in-range 3)])
      (define b (begun model others rounds))
      (refuse! b)
      (go-on! b others rounds)
      (check-equal? (predict b X) refreshed))
    (define failed (begun model others 1))
    (booster-set-params! failed monotone)
    (check-exn #rx"Monotonic constraint" (lambda () (booster-update-one-iter! failed 1 others)))
    (refuse! failed)
    (booster-set-params! failed refresh)
    (refused read booster-update-one-iter! ("a round that updates trees failed before")
             (booster-update-one-iter! failed 1 others)))

  (test-case "another kind of booster has no part in an update that failed"
    (define others (other-labels one))
    (define b (begun (fit one) others 0))
    (booster-set-params! b monotone)
    (check-exn #rx"Monotonic constraint" (lambda () (booster-update-one-iter! b 0 others)))
    (booster-set-params! b '((process_type . "default")
                             (monotone_constraints . "(0)")
                             (updater . "coord_descent")
                             (booster . "gblinear")))
    (booster-update-one-iter! b 0 others)
    (check-equal? (booster-boosted-rounds b) 1))

  (test-case "a number of trees that no round had does not end an update"
    (define others (other-labels one))
    (define model (fit one))
    (define b (begun model others 0))
    (booster-set-params! b '((process_type . "default") (num_parallel_tree . 2)))
    (refused read booster-set-params!
             ("the parameters give a round other trees than those to update" "1 for" "2 for")
             (booster-set-params! b refresh))
    (booster-set-param! b 'num_parallel_tree 1)
    (booster-set-params! b refresh)
    (go-on! b others 0)
    (check-equal? (predict b X) (predict (train others #:rounds 3 #:from model #:params refresh) X)))

  (test-case "the configuration of another version of XGBoost leaves an update as it was"
    (define others (other-labels one))
    (define model (fit one))
    (define b (begun model others 1))
    (define config
      (regexp-replace #rx"\"version\":\\[[0-9,]*\\]" (booster-config b) "\"version\":[1,0,0]"))
    (check-not-equal? config (booster-config b))
    (booster-set-config! b config)
    (go-on! b others 1)
    (check-equal? (predict b X) (predict (train others #:rounds 3 #:from model #:params refresh) X))
    (define waits (begun model others 1))
    (booster-set-params! waits '((eta . 0.1)))
    (booster-set-config! waits config)
    (refused read booster-update-one-iter! ("an update of trees needs the updater refresh or prune")
             (booster-update-one-iter! waits 1 others)))

  (test-case "a round of an update counts if the log callback raises after it"
    (define others (other-labels one))
    (define model (fit one))
    (define b (begun model others 0))
    ;; With a verbosity of 2, `prune` gives a line for each tree.
    (define prune '((process_type . "update") (updater . "refresh,prune")))
    (define (stop _line)
      (error "no more lines"))
    (dynamic-wind
     (lambda () (xgboost-register-log-callback! void))
     (lambda ()
       (booster-set-params! b (cons '(verbosity . 2) prune))
       (xgboost-register-log-callback! stop)
       (for ([round (in-range 3)])
         (check-exn #rx"no more lines" (lambda () (booster-update-one-iter! b round others)))
         (check-equal? (booster-boosted-rounds b) (add1 round)))
       (xgboost-register-log-callback! void)
       (booster-set-params! b quiet))
     (lambda () (xgboost-register-log-callback! #f)))
    (check-equal? (predict b X)
                  (predict (train others #:rounds 3 #:from model #:params (append quiet prune)) X))))
