#lang racket/base

;; How far XGBoost got in a call that failed.  It tells only the error, so a copy of the
;; booster takes the same steps one by one: it scores with no metric, and then with each.

(require (only-in json jsexpr->string string->jsexpr)
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt"
         (only-in "kept-outputs.rkt" copy-to-try quietly)
         (only-in "output-widths.rkt" booster-save-json-config))

(provide metrics-tried
         predicts?)

;; `use` gets a procedure that tells whether the copy scores a DMatrix with metrics, given as
;; their configurations, and the metrics of `b`.
(define (call-with-scorer who b use)
  (define config (string->jsexpr (booster-save-json-config b #:who who)))
  (define learner (hash-ref config 'learner))
  (define params (hash-ref learner 'learner_train_param))
  (define copy (copy-to-try who b #t))
  (define (load-metrics metrics)
    (define with-metrics
      (hash-set* learner
                 'metrics metrics
                 'learner_train_param (hash-set params 'disable_default_eval_metric "1")))
    (define text (jsexpr->string (hash-set config 'learner with-metrics)))
    (xgb-check who (quietly (lambda () (xgb-booster-load-json-config/raw copy text)))))
  (define (scores? dm metrics)
    (define (score)
      (define-values (status _len) (xgb-booster-eval-one-iter/raw copy 0 (list dm) '("") 0 #""))
      status)
    (load-metrics metrics)
    (status-or-size-ok? (quietly score)))
  (begin0 (use scores? (hash-ref learner 'metrics))
          (booster-free! copy)))

(define (predicts? who b dm)
  (call-with-scorer who b (lambda (scores? _metrics) (scores? dm '()))))

;; For a scoring of `dms` that failed: a list with a pair for each DMatrix that it came to, of
;; the metrics that scored it and the one that did not, or #f.  -> #f if all do now.
(define (metrics-tried who b dms)
  (define (try scores? metrics)
    (let next-matrix ([dms dms] [tried '()])
      (cond
        [(null? dms) #f]
        [(scores? (car dms) '())
         (let next-metric ([rest metrics] [passed '()])
           (cond
             [(null? rest) (next-matrix (cdr dms) (cons (cons passed #f) tried))]
             [(scores? (car dms) (list (car rest)))
              (next-metric (cdr rest) (cons (car rest) passed))]
             [else (reverse (cons (cons passed (car rest)) tried))]))]
        [else (reverse (cons (cons '() #f) tried))])))
  (call-with-scorer who b try))
