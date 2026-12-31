#lang racket/base

;; The learning rate of a forest after a round that failed, which XGBoost leaves divided by the
;; trees of a round.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           rackunit
           (only-in "../core/booster.rkt" booster-set-params!)
           "../main.rkt"
           (only-in "estimator-data.rkt" X numbers))

  (define data (dmatrix X #:labels numbers))
  (define ones (make-list (length numbers) 1))

  (define (rate b)
    (match-define (regexp #rx"\"learning_rate\":\"([^\"]*)\"" (list _ text)) (booster-config b))
    (string->number text))

  (define (forest . params)
    (train data #:rounds 2 #:max-depth 2
           #:params (append params '((num_parallel_tree . 4) (verbosity . 0)))))

  ;; Those of the tree_method "hist".
  (define histogram '((process_type . "default") (updater . "grow_quantile_histmaker")))

  ;; Parameters that XGBoost takes and with which each round fails, and ones that undo them.
  (define failures
    '(("an update" ((process_type . "update") (updater . "refresh")
                                              (monotone_constraints . "(1,0,0)"))
                   ((monotone_constraints . "(0,0,0)")))
      ("a tree method" ((tree_method . "exact") (max_depth . 0))
                       ((tree_method . "hist") (max_depth . 2)))
      ("constraints" ((interaction_constraints . "[[0,"))
                     ((interaction_constraints . "")))))

  (define rounds
    (list (lambda (b) (booster-update-one-iter! b 2 data))
          (lambda (b) (booster-train-one-iter! b 2 data ones ones))))

  (test-case "a round of a forest that fails leaves the learning rate as it was"
    (for* ([failure (in-list failures)]
           [round! (in-list rounds)]
           [named (in-list '("eta" "learning_rate"))])
      (match-define (list what breaking _repairing) failure)
      (with-check-info (['failure what])
        (define b (forest))
        (booster-set-params! b (cons (cons named 0.25) breaking))
        (for ([_ (in-range 2)])
          (check-exn exn:fail? (lambda () (round! b)))
          (check-equal? (rate b) 0.25))
        (check-equal? (rate (bytes->booster (booster->bytes b))) 0.25)
        (booster-reset! b)
        (check-equal? (rate b) 0.25))))

  (test-case "the learning rate that a failed round leaves is the one that was set last"
    (define b (forest))
    (booster-set-param! b 'interaction_constraints "[[0,")
    (for ([eta (in-list '(0.5 0.25 0.125))])
      (booster-set-param! b 'eta eta)
      (check-exn exn:fail? (lambda () (booster-update-one-iter! b 2 data)))
      (check-equal? (rate b) eta)))

  (test-case "the rounds after one that failed are those of a model without it"
    (for ([failure (in-list (cdr failures))])
      (match-define (list what breaking repairing) failure)
      (with-check-info (['failure what])
        (define-values (failed other) (values (forest) (forest)))
        (booster-set-params! failed breaking)
        (check-exn exn:fail? (lambda () (booster-update-one-iter! failed 2 data)))
        (for ([b (in-list (list failed other))])
          (booster-set-params! b repairing)
          (booster-update-one-iter! b 2 data))
        (check-equal? (predict failed X) (predict other X)))))

  (test-case "the updaters stay as they were named, or not named"
    (for ([params (in-list (list histogram '()))]
          [named? (in-list '("true" "false"))])
      (define b (forest))
      (booster-set-params! b (cons '(interaction_constraints . "[[0,") params))
      (check-exn exn:fail? (lambda () (booster-update-one-iter! b 2 data)))
      (for ([part (in-list (list "\"updater_seq\":\"grow_quantile_histmaker\""
                                 (string-append "\"specified_updater\":" named?)))])
        (check-regexp-match (regexp-quote part) (booster-config b))))))
