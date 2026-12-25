#lang racket/base

;; The scores of evaluation sets. A round's are '(("train" ("rmse" . 1.9)) ...).
;; A log has every round's, the newest first; a history is a log as
;; `booster-eval-history` returns it.

(require (only-in polars dataframe series)
         (only-in racket/dict dict-keys in-dict in-dict-values)
         (only-in racket/list remove-duplicates)
         (only-in racket/match match match-define)
         (only-in racket/sequence in-slice)
         (only-in racket/string string-append*)
         (only-in "../foreign/booster/inspect.rkt" parse-metric)
         (only-in "booster.rkt" score->string))

(provide eval-history->dataframe
         log->history
         parse-scores
         scores->string)

;; XGBoost scores every set by the same metrics, so a set's scores are known by
;; their place: its name may have a "-" or a ":". A name it gives twice, as for
;; "error" and "error@0.5", is one metric.
(define (parse-scores line sets)
  (match-define (cons _round parts) (regexp-split #rx"\t" line))
  (define metrics (quotient (length parts) (length sets)))
  (define (without-set set part)
    (match-define (cons key score) (parse-metric part))
    (cons (substring key (add1 (string-length set))) score))
  (if (zero? metrics)
      '()
      (for/list ([set (in-list sets)]
                 [own (in-slice metrics parts)])
        (cons set
              (remove-duplicates (for/list ([part (in-list own)]) (without-set set part))
                                 #:key car)))))

(define (log->history log)
  (define (prepend scores history)
    (for/list ([(set metrics) (in-dict scores)]
               [later-metrics (in-dict-values history)])
      (cons set
            (for/list ([(metric score) (in-dict metrics)]
                       [later (in-dict-values later-metrics)])
              (list* metric score later)))))
  (define empties
    (match log
      ['() '()]
      [(cons scores _)
       (for/list ([(set metrics) (in-dict scores)])
         (cons set (map list (dict-keys metrics))))]))
  (for/fold ([history empties]) ([scores (in-list log)])
    (prepend scores history)))

(define (five-decimals score)
  (score->string score (lambda (finite) (real->decimal-string finite 5))))

(define (scores->string round scores)
  (string-append* (format "[~a]" round)
                  (for*/list ([(set metrics) (in-dict scores)]
                              [(metric score) (in-dict metrics)])
                    (format "\t~a-~a:~a" set metric (five-decimals score)))))

(define (eval-history->dataframe history)
  (dataframe (for*/list ([(set metrics) (in-dict history)]
                         [(metric scores) (in-dict metrics)])
               (series scores #:name (string-append set "-" metric)))))
