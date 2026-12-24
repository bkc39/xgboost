#lang racket/base

;; Every keyword of the constructors, of training and of prediction has its effect.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-table)
           (only-in polars dataframe series)
           (only-in racket/dict keyword-apply/dict)
           (only-in racket/list make-list range)
           rackunit
           "../main.rkt"
           "input-kinds.rkt")

  (define rows
    '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 +nan.0 0.0) (0.5 3.0 2.0)
      (4.0 2.0 1.0) (1.5 1.5 +nan.0) (2.5 3.5 1.5) (0.0 1.0 0.0)))
  (define ys '(0 1 1 0 1 1 1 0))
  (define names '("a" "b" "c"))
  (define converters (list rows->table rows->dataframe))

  (define binary
    (train rows #:labels ys #:rounds 5 #:objective "binary:logistic" #:verbosity 0
           #:params '((min_child_weight . 0))))
  (define short (booster-slice binary 0 2))

  (define-values (indptr indices values) (rows->csr rows))
  (define columns (rows->columns rows))

  ;; Each in-place function, on the same rows.
  (define in-place
    (hash 'inplace-predict
          (lambda (b output end) (inplace-predict b rows #:output output #:iteration-end end))
          'inplace-predict-csr
          (lambda (b output end)
            (inplace-predict-csr b indptr indices values 3 #:output output #:iteration-end end))
          'inplace-predict-columns
          (lambda (b output end)
            (inplace-predict-columns b columns #:output output #:iteration-end end))))

  (test-case "in-place prediction honours #:output and #:iteration-end"
    (for* ([output (in-list '(value margin))]
           [(name predict-in-place) (in-hash in-place)])
      (define info (format "~a ~a" name output))
      (check-equal? (predict-in-place binary output 0) (predict binary rows #:output output) info)
      (check-equal? (predict-in-place binary output 2) (predict short rows #:output output) info))
    (for ([X (in-list (list rows (dmatrix rows)))])
      (check-equal? (predict binary X #:iteration-end 2) (predict short rows)))
    (check-not-equal? (predict binary rows) (predict binary rows #:output 'margin))
    (check-not-equal? (predict binary rows) (predict short rows)))

  (test-case "a column that a keyword names is not a feature"
    (define columns (append (apply map list rows) (list (range 8))))
    (define named '("a" "b" "c" "k"))
    (define inputs
      (list (dataset-table named columns)
            (dataframe (for/list ([column (in-list columns)] [name (in-list named)])
                         (series column #:name name)))))
    (define per-row
      '(#:labels #:weights #:base-margin #:qid #:label-lower-bound #:label-upper-bound))
    (define (name-column X keyword #:also [other #f])
      (define keywords (cons (cons keyword "k") (if other (list other) '())))
      (keyword-apply/dict dmatrix keywords (list X)))
    (for* ([X (in-list inputs)]
           [keyword (in-list per-row)])
      (define dm (name-column X keyword))
      (check-equal? (dmatrix-feature-names dm) names (format "~a" keyword))
      (check-equal? (dmatrix-cols dm) 3)
      (check-exn (regexp (format "#:columns has \"k\", the column of ~a" keyword))
                 (lambda ()
                   (name-column X keyword #:also '(#:columns . ("a" "k")))))
      (check-exn #rx"#:feature-names: 4 values for 3 feature columns"
                 (lambda ()
                   (name-column X keyword #:also '(#:feature-names . ("a" "b" "c" "k"))))))
    (define weighted
      (for/list ([row (in-list rows)] [y (in-list ys)]) (append row (list (add1 y) y))))
    (for ([convert (in-list converters)])
      (define X (convert weighted '("a" "b" "c" "w" "y")))
      (define model
        (train X #:labels "y" #:weights "w" #:evals (list (cons "same" X))
               #:rounds 1 #:verbosity 0))
      (for ([dm (in-list (booster-cache model))])
        (check-equal? (dmatrix-feature-names dm) names))
      (check-equal? (booster-feature-names model) names)))

  (test-case "#:missing holds for a table or DataFrame as an evaluation set"
    (define marked
      (for/list ([row (in-list rows)] [y (in-list ys)])
        (append (for/list ([x (in-list row)]) (if (eqv? x +nan.0) -1.0 x)) (list y))))
    (for ([convert (in-list converters)])
      (define X (convert marked '("a" "b" "c" "y")))
      (define model
        (train X #:labels "y" #:missing -1 #:evals (list (cons "same" X)) #:rounds 1 #:verbosity 0))
      (for ([dm (in-list (booster-cache model))])
        (check-equal? (dmatrix->list dm) rows))
      (check-equal? (length (booster-cache model)) 2)))

  (test-case "a base margin has at least one value per row"
    (check-exn #rx"0 values for 8 rows.*the #:base-margin argument of"
               (lambda () (dmatrix rows #:base-margin '())))
    (check-exn #rx"0 values for 8 rows.*the #:base-margin argument of"
               (lambda () (csr->dmatrix indptr indices values 3 #:base-margin '())))
    (check-exn #rx"0 values for 8 rows.*the xs argument of"
               (lambda () (dmatrix-set-base-margin! (dmatrix rows) '())))
    (check-equal? (dmatrix-base-margin (dmatrix rows #:base-margin (make-list 8 1)))
                  (make-list 8 1.0))))
