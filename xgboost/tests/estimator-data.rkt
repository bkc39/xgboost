#lang racket/base

;; A small problem of three classes for the tests of the estimators, with a missing value
;; in some of its rows, and what they ask of a result of either estimator.

(require (only-in racket/dict dict-ref)
         (only-in racket/match match-define match-lambda)
         "../main.rkt")

(provide X
         X-test
         booster-of
         classes
         labels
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

;; Few rounds, and no output.
(define quiet '((n_estimators . 6) (max_depth . 2) (verbosity . 0)))

(define booster-of
  (match-lambda
    [(? xgb-regressor-result? result) (xgb-regressor-result-booster result)]
    [result (xgb-classifier-result-booster result)]))

;; The numbers that a result predicts: the probabilities of a classifier.
(define (predict-with result data)
  (if (xgb-regressor-result? result)
      (xgb-regressor-predict result data)
      (xgb-classifier-predict-proba result data)))
