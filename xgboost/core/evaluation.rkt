#lang racket/base

;; The scores of evaluation sets. A round's are '(("train" ("rmse" . 1.9)) ...).
;; A booster has a log of every round's, the newest first, to which adding a round
;; costs the same however many there are. A history is a log by set and metric. In `cv`
;; a score is that of all folds, a pair of their mean and standard deviation.

(require (only-in polars dataframe series)
         (only-in racket/dict dict-keys dict-ref in-dict in-dict-values)
         (only-in racket/list check-duplicates remove-duplicates)
         (only-in racket/match match match-define)
         (only-in racket/sequence in-slice)
         (only-in racket/string string-append*)
         (only-in "../foreign/booster/inspect.rkt" parse-metric)
         (only-in "../foreign/structs.rkt"
                  booster-impl-best-round
                  booster-impl-earlier-rounds
                  booster-impl-log)
         (only-in "booster.rkt" score->string))

(provide add-scores
         booster-eval-history
         booster-first-round
         booster-history-best
         check-same-metrics
         check-same-names
         eval-history->dataframe
         evaluation-set-name
         history-metrics
         log->history
         metric-fn-scores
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

;; As Python's estimators name them.
(define (evaluation-set-name i)
  (format "validation_~a" i))

(define (metric-fn-scores metric-fn predictions dm)
  (define result (metric-fn predictions dm))
  (for/list ([(name score) (in-dict (if (list? result) result (list result)))])
    (cons name (real->double-flonum score))))

;; Puts the scores of a metric function, '(("train" ("mape" . 0.1)) ...), after
;; those of XGBoost, which may have none.
(define (add-scores who scores own)
  (for/list ([(set own-metrics) (in-dict own)])
    (define metrics (append (dict-ref scores set '()) own-metrics))
    (define repeated (check-duplicates (dict-keys metrics)))
    (when repeated
      (raise-arguments-error who
                             "#:metric-fn returned a metric twice, or one that XGBoost computes"
                             "metric" repeated
                             "evaluation set" set))
    (cons set metrics)))

(define (metric-names scores)
  (for/list ([entry (in-list scores)])
    (match-define (cons set metrics) entry)
    (cons set (map car metrics))))

(define (check-same-metrics who round first-scores scores)
  (define first-names (metric-names first-scores))
  (define names (metric-names scores))
  (unless (equal? names first-names)
    (for ([set (in-list (dict-keys (if (null? names) first-names names)))])
      (define before (dict-ref first-names set '()))
      (define after (dict-ref names set '()))
      (unless (equal? after before)
        (raise-arguments-error who
                               "#:metric-fn, or a callback, changed the metrics after round 0"
                               "evaluation set" set
                               "metrics of round 0" before
                               "metrics" after
                               "round" round)))))

(define (check-same-names who round fold first-scores scores)
  (define first-names (metric-names first-scores))
  (define names (metric-names scores))
  (unless (equal? names first-names)
    (raise-arguments-error who
                           "#:metric-fn, or a callback, gave the folds different metrics"
                           "metrics of fold 0" first-names
                           "fold" fold
                           "its metrics" names
                           "round" round)))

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

(define (booster-eval-history b)
  (log->history (booster-impl-log b)))

;; The number in the model of the first round of its history.
(define booster-first-round booster-impl-earlier-rounds)

;; The number of the best round of its history, or #f. The attribute that
;; `booster-best-iteration` reads may be of an earlier training.
(define booster-history-best booster-impl-best-round)

;; The metrics that have a score, in the order of the first set.
(define (history-metrics history)
  (remove-duplicates (for*/list ([metrics (in-dict-values history)]
                                 [(metric scores) (in-dict metrics)]
                                 #:when (pair? scores))
                       metric)))

(define (five-decimals score)
  (score->string score (lambda (finite) (real->decimal-string finite 5))))

(define (printed-score score)
  (match score
    [(cons mean deviation) (string-append (five-decimals mean) "+" (five-decimals deviation))]
    [_ (five-decimals score)]))

(define (scores->string round scores)
  (string-append* (format "[~a]" round)
                  (for*/list ([(set metrics) (in-dict scores)]
                              [(metric score) (in-dict metrics)])
                    (format "\t~a-~a:~a" set metric (printed-score score)))))

(define (eval-history->dataframe history)
  (dataframe (for*/list ([(set metrics) (in-dict history)]
                         [(metric scores) (in-dict metrics)])
               (series scores #:name (string-append set "-" metric)))))
