#lang racket/base

(require (only-in xgboost make-dmatrix predict train xgboost-version))

(define labels '(3.5 3.5 6.5 2.0))
(define data (make-dmatrix '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)) #:labels labels))
(define booster
  (train data
         #:objective "reg:squarederror"
         #:eta 0.5
         #:rounds 50
         #:verbosity 0
         #:params '((min_child_weight . 0) (lambda . 0))))

(define predictions
  (for/list ([p (predict booster data)])
    p))
(for ([p (in-list predictions)]
      [label (in-list labels)])
  (unless (< (abs (- p label)) 0.05)
    (raise-user-error 'train "predicted ~a for ~a" predictions labels)))
(printf "Racket ~a: XGBoost ~a predicts ~a\n" (version) (xgboost-version) predictions)
