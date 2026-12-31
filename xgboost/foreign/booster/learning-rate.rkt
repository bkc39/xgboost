#lang racket/base

;; XGBoost divides the learning rate by the trees of a forest for each round, and does not put it
;; right if the round fails.  Only the configuration tells the rate, so it is read before the
;; first round after each change of the parameters.

(require (only-in racket/match match)
         "../raw/booster.rkt"
         (only-in "../structs.rkt" booster-impl-rate set-booster-impl-rate!)
         (only-in "global-config.rkt" quietly)
         (only-in "output-widths.rkt" booster-save-json-config))

(provide forget-rate!
         learn-rate!
         restore-rate!)

;; What is learned while another thread changes the parameters gets into a box that no later
;; call looks into.  trees?: whether the number of trees may be another, and not only the rate.
(define (forget-rate! b #:trees? [trees? #t])
  (when (or trees? (not (eq? (unbox (booster-impl-rate b)) 'undivided)))
    (set-booster-impl-rate! b (box #f))))

(define (learn-rate! who b)
  (define kept (booster-impl-rate b))
  (unless (unbox kept)
    (set-box! kept (rate-params (booster-save-json-config b #:who who)))))

;; One expression, as a search takes half as long as to make the configuration.  XGBoost sorts
;; the names.
(define forest
  (regexp (string-append "\"num_parallel_tree\":\"([2-9]|[1-9][0-9]+)\""
                         ".*?\"updater_seq\":(\"[^\"]*\")"
                         ".*?\"specified_updater\":(true|false)"
                         ".*?\"learning_rate\":(\"[^\"]*\")")))

;; XGBoost takes the updaters of the tree_method unless they are named again.
(define (rate-params config)
  (match (regexp-match forest config)
    [(list _ _trees updaters named? rate)
     (format "{\"params\":[[\"learning_rate\",~a]~a]}"
             rate
             (if (equal? named? "true") (format ",[\"updater\",~a]" updaters) ""))]
    [#f 'undivided]))

(define (restore-rate! b)
  (define params (unbox (booster-impl-rate b)))
  (when (string? params)
    (quietly (lambda () (xgb-booster-set-params/raw b params)))))
