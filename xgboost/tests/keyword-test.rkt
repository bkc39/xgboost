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
  (define plain (train rows #:labels ys #:rounds 5 #:max-depth 3 #:verbosity 0))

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

  (define predictors
    (hash-set in-place 'predict
              (lambda (b output end) (predict b rows #:output output #:iteration-end end))))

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

  (test-case "an #:iteration-end that the model cannot use is refused"
    (define linear
      (train rows #:labels ys #:rounds 5 #:params '((booster . "gblinear") (verbosity . 0))))
    (check-equal? (predict linear rows #:iteration-end 5) (predict linear rows))
    (check-exn #rx"iteration range [(]0, 2[)] leaves out some of the 5 rounds"
               (lambda () (predict linear rows #:iteration-end 2)))
    (for ([predict (in-hash-values predictors)])
      (check-exn #rx"iteration range [(]0, 6[)] is empty or past the last of 5 boosted rounds"
                 (lambda () (predict binary 'value 6)))))

  (test-case "'best is refused for a gblinear model, unless its best round is the last"
    (define dtrain (dmatrix rows #:labels ys))
    (define (fit-linear maximize?)
      (train dtrain
             #:rounds 4
             #:evals (list (cons "train" dtrain))
             #:early-stopping-rounds 4
             #:maximize? maximize?
             #:verbose-eval #f
             #:params '((booster . "gblinear") (updater . "coord_descent") (verbosity . 0))))
    (define last-is-best (fit-linear #f))
    (check-equal? (booster-best-iteration last-is-best) 3)
    (check-equal? (predict last-is-best rows #:iteration-end 'best) (predict last-is-best rows))
    (define first-is-best (fit-linear #t))
    (check-equal? (booster-best-iteration first-is-best) 0)
    (for* ([model (in-list (list first-is-best
                                 (model-bytes->booster (booster->model-bytes first-is-best))))]
           [(name predict-with) (in-hash predictors)])
      (check-exn (regexp (format (string-append "^~a: contract violation.*"
                                                "a gblinear model has only its last round, 3, "
                                                "and its best is 0.*"
                                                "in: the #:iteration-end argument of")
                                 name))
                 (lambda () (predict-with model 'value 'best)))))

  (test-case "a column that a keyword names is not a feature"
    (define cells (append (apply map list rows) (list (range 8))))
    (define named '("a" "b" "c" "k"))
    (define inputs
      (list (dataset-table named cells)
            (dataframe (for/list ([column (in-list cells)] [name (in-list named)])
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
               #:rounds 1 #:verbosity 0 #:verbose-eval #f))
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
        (train X #:labels "y" #:missing -1 #:evals (list (cons "same" X)) #:rounds 1 #:verbosity 0
               #:verbose-eval #f))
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
                  (make-list 8 1.0)))

  (test-case "a prediction has the training data's missing values"
    (define with-marks
      (for/list ([row (in-list rows)])
        (for/list ([x (in-list row)]) (if (eqv? x +nan.0) 1/10 x))))
    (define expected (predict plain rows))
    (define-values (offsets places cells) (rows->csr with-marks))
    (check-equal? (predict plain with-marks #:missing 1/10) expected)
    (check-equal? (inplace-predict plain with-marks #:missing 1/10) expected)
    (check-equal? (inplace-predict-csr plain offsets places cells 3 #:missing 1/10) expected)
    (check-equal? (inplace-predict-columns plain (rows->columns with-marks) #:missing 1/10)
                  expected)
    (check-equal? (predict (train with-marks #:labels ys #:missing 1/10 #:rounds 5
                                  #:max-depth 3 #:verbosity 0)
                           rows)
                  expected))

  (test-case "#:params takes a hash or pairs, of every kind of value"
    (define expected (predict plain rows))
    (for ([params (in-list (list (hash 'verbosity 0 'max_depth 3)
                                 '((verbosity . 0) (max_depth . 3))
                                 '(("verbosity" . "0") ("max_depth" . "3"))
                                 '((#:verbosity . 0) (max-depth . 3))
                                 '((verbosity . 0) (max_depth . 3) (eta . 3/10)
                                   (tree_method . hist) (validate_parameters . #t)
                                   (interaction_constraints . "[[0, 1, 2]]"))))])
      (check-equal? (predict (train rows #:labels ys #:params params #:rounds 5) rows) expected))
    (define scored
      (train rows #:labels ys #:rounds 1
             #:params '((verbosity . 0) (eval_metric . "rmse") (eval_metric . "mae"))))
    (define line
      (booster-eval-one-iter scored 0 (list (cons "x" (dmatrix rows #:labels ys)))))
    (check-equal? (sort (hash-keys (parse-eval-line line)) string<?) '("x-mae" "x-rmse"))))
