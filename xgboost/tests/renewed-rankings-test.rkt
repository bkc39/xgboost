#lang racket/base

;; When XGBoost ranks or sorts the queries and labels of a DMatrix again, so that it may be
;; used once more after a change, and when it does not.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector)
           (only-in racket/list make-list range take)
           rackunit
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-eval-one-iter
                               booster-load-model-from-bytes!
                               booster-serialize-to-bytes
                               booster-unserialize-from-bytes!
                               booster-update-one-iter!
                               dmatrix-set-float-info!))
           "../main.rkt"
           "refusal.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))
  (define sides (for/list ([i (in-range 24)]) (modulo (quotient (* 5 i) 3) 2)))
  (define quiet '((verbosity . 0) (nthread . 1) (max_depth . 2)))

  (define two '(12 12))
  (define six '(4 4 4 4 4 4))

  (define (data labels #:group [sizes #f] #:rows [cells rows])
    (dmatrix cells #:labels labels #:group sizes))

  (define (ranker objective . params)
    (define b (booster))
    (booster-set-params! b (append (list* (cons 'objective objective) params) quiet))
    b)

  (define (scoring . metrics)
    (train (data sides) #:rounds 1 #:params quiet #:eval-metric metrics))

  (define (score b dm)
    (booster-eval-one-iter b 0 (list (cons "valid" dm))))

  ;; A booster in the state of `b`, for which XGBoost has kept nothing.
  (define (copy-of b)
    (define copy (booster))
    (foreign:booster-unserialize-from-bytes! copy (foreign:booster-serialize-to-bytes b))
    copy)

  ;; same: a new DMatrix with the data of `dm`.
  (define (check-scores b dm same)
    (define expected
      (foreign:booster-eval-one-iter (copy-of b) 0 (list (cons "valid" same))))
    (check-equal? (score b dm) expected))

  (define (check-trains b round dm same)
    (define copy (copy-of b))
    (foreign:booster-update-one-iter! copy round same)
    (booster-update-one-iter! b round dm)
    (check-equal? (booster->model-bytes b) (booster->model-bytes copy)))

  (define (check-score-refused b dm)
    (check-refused 'read 'booster-eval-one-iter '("scored it first" "make a new DMatrix")
                   (lambda () (score b dm))))

  (define (check-round-refused b round dm)
    (check-refused 'read 'booster-update-one-iter! '("than in the last round" "make a new DMatrix")
                   (lambda () (booster-update-one-iter! b round dm))))

  (define (check-order-refused who use!)
    (check-refused 'read who '("labels in another order of size" "make a new DMatrix") use!))

  (test-case "labels that XGBoost takes for whole numbers are ranked"
    (define near (map (lambda (side) (if (= side 1) 1.0000005 5e-7)) sides))
    (for* ([metric (in-list '("map" "pre@2" "ndcg"))]
           [sizes (in-list (list (cons two six) (cons six two)))])
      (define dm (data near #:group (car sizes)))
      (define b (scoring metric))
      (check-scores b dm (data near #:group (car sizes)))
      (dmatrix-set-group! dm (cdr sizes))
      (check-score-refused b dm))
    (for ([objective (in-list '("rank:map" "rank:ndcg"))])
      (define dm (data near #:group two))
      (define b (ranker objective))
      (booster-update-one-iter! b 0 dm)
      (dmatrix-set-group! dm six)
      (check-round-refused b 1 dm)))

  (test-case "ndcg takes a label for the whole number below it"
    (define near (map (lambda (grade) (+ grade 5e-7)) sides))
    (define dm (data near #:group two))
    (define b (scoring "ndcg"))
    (score b dm)
    (dmatrix-set-label! dm sides)
    (check-scores b dm (data sides #:group two)))

  (test-case "a configuration makes the metrics again, if it is not of another version"
    (for ([metric (in-list '("ndcg" "map"))])
      (define dm (data sides #:group two))
      (define b (scoring metric))
      (score b dm)
      (dmatrix-set-group! dm six)
      (define config (booster-config b))
      (define other (regexp-replace #rx"\"version\": *\\[[0-9]+" config "\"version\":[2"))
      (check-not-equal? other config)
      (booster-set-config! b other)
      (check-score-refused b dm)
      (booster-set-config! b config)
      (check-scores b dm (data sides #:group six))
      (dmatrix-set-group! dm two)
      (check-score-refused b dm)))

  (test-case "a snapshot makes the metrics again, if it is not of another version"
    (define b (scoring "ndcg"))
    (define dm (data sides #:group two))
    (score b dm)
    (dmatrix-set-group! dm six)
    (define snapshot (foreign:booster-serialize-to-bytes b))
    (define other (regexp-replace* #rx#"(version[^i]*i)\3" snapshot #"\\1\2"))
    (check-not-equal? other snapshot)
    (foreign:booster-unserialize-from-bytes! b other)
    (check-score-refused b dm)
    (foreign:booster-unserialize-from-bytes! b snapshot)
    (check-scores b dm (data sides #:group six))
    (dmatrix-set-group! dm two)
    (check-score-refused b dm))

  (test-case "a configuration leaves what the objective has ranked"
    (define dm (data sides #:group two))
    (define b (ranker "rank:ndcg"))
    (booster-update-one-iter! b 0 dm)
    (dmatrix-set-group! dm six)
    (booster-set-config! b (booster-config b))
    (check-round-refused b 1 dm))

  (test-case "ndcg ranks again with another gain"
    (define dm (data sides #:group two))
    (define b (ranker "rank:ndcg"))
    (booster-update-one-iter! b 0 (data sides #:group two))
    (score b dm)
    (dmatrix-set-group! dm six)
    (check-score-refused b dm)
    (booster-set-param! b "ndcg_exp_gain" 0)
    (check-scores b dm (data sides #:group six))
    (dmatrix-set-group! dm two)
    (check-score-refused b dm))

  (test-case "an objective ranks again with other parameters, or if it is another"
    (define (check-change change!)
      (define dm (data sides #:group two))
      (define b (ranker "rank:ndcg"))
      (booster-update-one-iter! b 0 dm)
      (dmatrix-set-group! dm six)
      (check-round-refused b 1 dm)
      (change! b)
      (check-trains b 1 dm (data sides #:group six))
      (dmatrix-set-group! dm two)
      (check-round-refused b 2 dm))
    (define ((with-param key value) b)
      (booster-set-param! b key value))
    (check-change (with-param "lambdarank_num_pair_per_sample" 3))
    (check-change (with-param "ndcg_exp_gain" 0))
    (check-change (with-param "objective" "rank:pairwise"))
    (define (there-and-back! b)
      (booster-set-param! b "objective" "rank:map")
      (booster-set-param! b "objective" "rank:ndcg"))
    (check-change there-and-back!))

  (test-case "equal labels are compared without a list of them"
    (define n 30000)
    (define labels (for/list ([i (in-range n)]) (modulo (* 7 i) 2)))
    (define dm (data labels #:group (make-list (quotient n 10) 10) #:rows (map list labels)))
    (define b (ranker "rank:ndcg"))
    (define (allocated use!)
      (define before (current-memory-use 'cumulative))
      (use!)
      (- (current-memory-use 'cumulative) before))
    (booster-update-one-iter! b 0 dm)
    (score b dm)
    (dmatrix-set-label! dm labels)
    ;; A list of both takes 32 bytes for each label, and to sort them more.
    (check-true (< (allocated (lambda () (score b dm))) (* 64 n)))
    (dmatrix-set-label! dm labels)
    (check-true (< (allocated (lambda () (booster-update-one-iter! b 1 dm))) (* 64 n))))

  (test-case "a booster that is reset has kept nothing"
    (define dm (data sides #:group two))
    (define b (ranker "rank:ndcg"))
    (define (use!)
      (booster-update-one-iter! b 0 dm)
      (score b dm))
    (use!)
    (booster-reset! b)
    (dmatrix-set-group! dm six)
    (check-trains b 0 dm (data sides #:group six))
    (check-scores b dm (data sides #:group six)))

  (test-case "the data is checked again for another model"
    (define dm (data sides #:group '(24 0)))
    (define b (scoring "rmse"))
    (booster-update-one-iter! b 1 dm)
    (define map-model (train (data sides #:group two) #:rounds 1
                             #:params (cons '(objective . "rank:map") quiet)))
    (foreign:booster-load-model-from-bytes! b (booster->model-bytes map-model))
    (check-refused 'read 'booster-update-one-iter! '("query")
                   (lambda () (booster-update-one-iter! b 1 dm))))

  (test-case "the order of equal times counts for survival:cox, and not for its metric"
    (define others (for/list ([i (in-range 4 24)]) (quotient i 2)))
    (define rising (list* 1 1 1 1 others))
    (define swapped (list* 1 0.5 1 1 others))
    (define cox "survival:cox")
    (define (train-and-relabel first-times next-times)
      (define dm (data first-times))
      (define b (ranker cox))
      (booster-update-one-iter! b 0 dm)
      (dmatrix-set-label! dm next-times)
      (values b dm))
    (for ([next-times (in-list (list rising (list* 0.25 0.5 0.5 1 others)))])
      (define-values (b dm) (train-and-relabel rising next-times))
      (check-trains b 1 dm (data next-times)))
    (define-values (b relabeled) (train-and-relabel swapped rising))
    (check-order-refused 'booster-update-one-iter!
                         (lambda () (booster-update-one-iter! b 1 relabeled)))
    (define dm (data swapped))
    (define scorer (scoring "cox-nloglik"))
    (score scorer dm)
    (dmatrix-set-label! dm rising)
    (check-scores scorer dm (data rising))
    (check-order-refused 'booster-update-one-iter!
                         (lambda () (booster-update-one-iter! (ranker cox) 0 dm))))

  (test-case "labels are sorted again if there are more or fewer"
    (define times (range 1 25))
    (define dm (data times))
    (define b (scoring "cox-nloglik"))
    (score b dm)
    (dmatrix-set-label! dm (reverse times))
    (check-order-refused 'booster-eval-one-iter (lambda () (score b dm)))
    (foreign:dmatrix-set-float-info! dm "label" (f32vector))
    (score b dm)
    (dmatrix-set-label! dm (reverse times))
    (check-scores b dm (data (reverse times))))

  (test-case "a metric keeps a ranking for each OS thread"
    (define (in-own-thread thunk)
      (define result #f)
      (thread-wait (thread (lambda () (set! result (thunk))) #:pool 'own))
      result)
    (define dm (data sides #:group two))
    (define b (scoring "map"))
    (define (new-score sizes)
      (score (copy-of b) (data sides #:group sizes)))
    (check-equal? (in-own-thread (lambda () (score b dm))) (new-score two))
    (dmatrix-set-group! dm six)
    (check-equal? (score b dm) (new-score six))
    (dmatrix-set-group! dm two)
    (check-score-refused b dm))

  (test-case "a configuration needs lambdarank_unbiased biases for the places of the model"
    (define (unbiased pairs sizes)
      (define b
        (ranker "rank:ndcg"
                '(lambdarank_unbiased . 1)
                (cons 'lambdarank_num_pair_per_sample pairs)))
      (define dm (data sides #:group sizes))
      (booster-update-one-iter! b 0 dm)
      (values b dm))
    (define (check-biases-refused b config)
      (define before (foreign:booster-serialize-to-bytes b))
      (check-refused 'read 'booster-set-config! '("lambdarank_unbiased biases" "places of the model")
                     (lambda () (booster-set-config! b config)))
      (check-equal? (foreign:booster-serialize-to-bytes b) before))
    (define-values (b dm) (unbiased 4 six))
    (define-values (longer _longer-dm) (unbiased 12 two))
    (check-biases-refused b (booster-config longer))
    (define config (booster-config b))
    (define shorter (regexp-replace #rx"(\"tj-\":\\[[^],]*),[^]]*" config "\\1"))
    (check-not-equal? shorter config)
    (check-biases-refused b shorter)
    (booster-set-config! b config)
    (check-pred void? (booster-update-one-iter! b 1 dm))
    (booster-set-config! longer config)
    (check-pred void? (booster-update-one-iter! longer 1 dm)))

  (test-case "after a configuration without biases there is room for more rows"
    (define unbiased '(lambdarank_unbiased . 1))
    (define b (ranker "rank:ndcg" unbiased))
    (define small
      (dmatrix (take rows 8) #:labels (take sides 8) #:group '(4 4)))
    (booster-update-one-iter! b 0 small)
    (define dm (data sides #:group two))
    (check-refused 'read 'booster-update-one-iter! '("train on the largest first")
                   (lambda () (booster-update-one-iter! b 0 dm)))
    (booster-set-config! b (booster-config (ranker "rank:ndcg" unbiased)))
    (check-trains b 0 dm (data sides #:group two))))
