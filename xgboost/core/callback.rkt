#lang racket/base

;; Callbacks: procedures called around training and each round, which get the
;; model, the round and the log of "evaluation.rkt". A round's hook returns #t
;; to stop the training.

(require (only-in racket/match match match-define)
         (only-in "booster.rkt" booster-set-best!)
         "evaluation.rkt")

(provide (struct-out training-callback)
         built-in-callbacks
         early-stopping
         print-scores)

(struct training-callback (before-training before-iteration after-iteration after-training))

(define (print-scores period)
  (define print-skipped #f)
  (define (before-training _model)
    (set! print-skipped #f))
  (define (after-iteration _model round log)
    (match-define (cons scores _) log)
    (define (print-round)
      (displayln (scores->string round scores)))
    (define due? (zero? (remainder round period)))
    (unless (null? scores)
      (set! print-skipped (and (not due?) print-round))
      (when due?
        (print-round))))
  (define (after-training _model)
    (when print-skipped
      (print-skipped)))
  (training-callback before-training void after-iteration after-training))

(define (maximized? metric)
  (and (regexp-match? #rx"^(auc|pre|map|ndcg)" metric) (not (equal? metric "mape"))))

;; Decided by the last metric of the last set. The first score is the best, even
;; NaN, which no score improves on.
(define (early-stopping #:rounds rounds
                        #:maximize? [maximize? 'auto]
                        #:min-delta [min-delta 0])
  (define best #f)
  (define waited 0)
  (define (improves? metric score)
    (cond
      [(not best) #t]
      [(if (eq? maximize? 'auto) (maximized? metric) maximize?) (> (- score min-delta) best)]
      [else (> (- best min-delta) score)]))
  (define (before-training _model)
    (set! best #f)
    (set! waited 0))
  (define (after-iteration model round log)
    (define-values (metric score)
      (match log
        [(cons (list _ ... (list _ _ ... (cons metric score))) _) ;; noqa
         (values metric score)]
        [_
         (raise-arguments-error 'train
                                "#:early-stopping-rounds has no metric to go by"
                                "rounds" rounds)]))
    (cond
      [(improves? metric score)
       (set! best score)
       (set! waited 0)
       (booster-set-best! model round score)]
      [else (set! waited (add1 waited))])
    (>= waited rounds))
  (training-callback before-training void after-iteration void))

(define (built-in-callbacks #:verbose-eval verbose-eval
                            #:early-stopping-rounds early-stopping-rounds
                            #:maximize? maximize?)
  (append (if verbose-eval
              (list (print-scores (if (eq? verbose-eval #t) 1 verbose-eval)))
              '())
          (if early-stopping-rounds
              (list (early-stopping #:rounds early-stopping-rounds #:maximize? maximize?))
              '())))
