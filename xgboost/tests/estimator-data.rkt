#lang racket/base

;; A small problem of three classes for the tests of the estimators, with a missing value
;; in some of its rows, and what they ask of a result of any estimator.

(require (only-in json string->jsexpr)
         (only-in racket/dict dict-ref)
         (only-in racket/list append-map)
         (only-in racket/match match match-define match-lambda)
         rackunit
         (only-in threading ~>)
         "../main.rkt"
         (only-in "fixtures.rkt" call-with-temporary-directory))

(provide X
         X-test
         booster-of
         check-configured
         classes
         copies
         labels
         mark
         numbers
         numbers-test
         predict-with
         quiet
         relabel)

(define (draw-rows start end)
  (for/list ([i (in-range start end)])
    (define (draw step limit)
      (/ (exact->inexact (modulo (* step i) limit)) limit))
    (list (draw 7 23) (if (zero? (modulo i 9)) +nan.0 (draw 5 17)) (draw 11 19))))

(define X (draw-rows 0 90))
(define X-test (draw-rows 90 130))

(define (row->number row)
  (match-define (list a b c) row)
  (+ (* 4 a) (if (eqv? b +nan.0) 1.5 (* 2 b)) (- (* c c))))

(define numbers (map row->number X))
(define numbers-test (map row->number X-test))

(define classes '("high" "low" "mid"))
(define (number->label x)
  (cond
    [(< x 2.0) "low"]
    [(< x 3.5) "mid"]
    [else "high"]))
(define labels (map number->label numbers))

;; The labels with the class of the same place in `names` instead.
(define (relabel names)
  (define renamed (map cons classes names))
  (for/list ([label (in-list labels)])
    (dict-ref renamed label)))

;; `rows` with `marker` where a value is missing.
(define (mark rows marker)
  (for/list ([row (in-list rows)])
    (for/list ([x (in-list row)]) (if (eqv? x +nan.0) marker x))))

;; Few rounds, and no output.
(define quiet '((n_estimators . 6) (max_depth . 2) (verbosity . 0)))

(define booster-of
  (match-lambda
    [(? xgb-regressor-result? result) (xgb-regressor-result-booster result)]
    [(? xgb-ranker-result? result) (xgb-ranker-result-booster result)]
    [result (xgb-classifier-result-booster result)]))

;; The model `b` in each form that it is kept in, loaded again.
(define (copies b)
  (call-with-temporary-directory
   (lambda (dir)
     (append (for/list ([name (in-list '("model.ubj" "model.json"))])
               (define file (build-path dir name))
               (save-model b file)
               (load-model file))
             (list (bytes->booster (booster->bytes b))
                   (model-bytes->booster (booster->model-bytes b)))))))

;; Every value in the JSON of a configuration that has the name `key`.
(define (config-values config key)
  (match config
    [(? hash?)
     (for*/list ([(own-key value) (in-hash config)]
                 [found (in-list (if (eq? own-key key) (list value) (config-values value key)))])
       found)]
    [(? list?) (append-map (lambda (part) (config-values part key)) config)]
    [_ '()]))

(define (configured result key)
  (match (~> result booster-of booster-config string->jsexpr (config-values key))
    [(cons (? string? value) _) (or (string->number value) value)]
    [_ #f]))

(define-check (check-configured result key expected)
  (define value (configured result key))
  (unless (if (number? expected) (< (abs (- value expected)) 1e-6) (equal? value expected))
    (with-check-info (['parameter key] ['value value] ['expected expected])
      (fail-check))))

;; The numbers that a result predicts: the probabilities of a classifier.
(define (predict-with result data)
  (if (xgb-regressor-result? result)
      (xgb-regressor-predict result data)
      (xgb-classifier-predict-proba result data)))
