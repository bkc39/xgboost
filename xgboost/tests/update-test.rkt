#lang racket/base

;; Updates of the trees of a model, with a process_type of "update".

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           (only-in "estimator-data.rkt" X numbers))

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
      (check-exn (regexp (format "^~a: .*~a" who pattern)) update!))
    (check-equal? (booster->bytes b) bytes)
    (check-equal? (predict b X) before)
    (check-equal? (predict b one) before))

  (test-case "an update that XGBoost cannot make leaves the model and its next rounds as they were"
    (define (dropping)
      (fit one '(booster . "dart") '(rate_drop . 0.5) '(one_drop . 1)))
    (define model (dropping))
    (refused-update "weight_drop" model)
    (define untried (dropping))
    (define ones (make-list n 1))
    (define gradient (for/list ([i (in-range n)]) (- (modulo i 3) 1)))
    (for ([b (in-list (list model untried))])
      (booster-train-one-iter! b 3 one gradient ones))
    (check-equal? (predict model X) (predict untried X)))

  (test-case "a refresh of trees with several outputs is an error, with or without multi_strategy"
    (define model (fit two #:rounds 2 '(multi_strategy . "multi_output_tree")))
    (for ([b (in-list (list model (reread model)))]
          [params (in-list (list '() '((multi_strategy . "multi_output_tree"))))])
      (check-exn #rx"^train: .*not yet implemented"
                 (lambda () (train two #:rounds 1 #:from b #:params (append params refresh)))))))
