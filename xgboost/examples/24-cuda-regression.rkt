#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag '("ex-cuda-regression" "ex-cuda-classification")]{Train on a GPU, predict on a CPU}

@margin-note{Source: @filepath{xgboost/examples/24-cuda-regression.rkt}}

This program trains on an NVIDIA GPU and predicts on the CPU, as for a server without one.
@secref["gpu-training"] says what it needs. The tumours are those of
@secref["ex-booster-snapshot"], and every fourth is kept for the test:

@chunk[<*>
(require datasets/core
         racket/list
         xgboost)

(provide accuracy)

(define tumours (load-dataset-table 'breast-cancer))
(define (select table rows)
  (dataset-table (dataset-table-names table)
                 (for/list ([column (in-vector (dataset-table-columns table))])
                   (map (lambda (row) (vector-ref column row)) rows))))

(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dataset-table-row-count tumours))))
(define test (select tumours test-rows))

(define fit
  (xgb-classifier-fit (select tumours training-rows) "diagnosis"
                      #:columns (remove* '("diagnosis" "id") (dataset-table-names tumours))
                      #:device "cuda"
                      #:n-estimators 100
                      #:max-depth 3))]

The model keeps the device, so set it before the predictions. At least 9 of 10 are right:

@chunk[<*>
(booster-set-param! (xgb-classifier-result-booster fit) 'device "cpu")

(define accuracy
  (/ (count equal?
            (vector->list (dataset-table-column test "diagnosis"))
            (xgb-classifier-predict fit test))
     (length test-rows)))

(printf "accuracy: ~a\n" (exact->inexact accuracy))]
