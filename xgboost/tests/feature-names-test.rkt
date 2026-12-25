#lang racket/base

;; Which names and types a DMatrix and a model have, and which data a model then takes.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           (only-in polars dataframe head series [column-names dataframe-names])
           (only-in racket/list first)
           rackunit
           "../main.rkt"
           "input-kinds.rkt")

  (define rows '((1.0 8.0) (2.0 6.0) (3.0 4.0) (4.0 2.0)))
  (define ys '(1.0 2.0 4.0 8.0))
  (define names '("a" "b"))
  (define converters (list rows->table rows->dataframe))

  (define (fit X #:labels [labels #f] #:rounds [rounds 2] #:evals [evals '()])
    (train X #:labels labels #:rounds rounds #:evals evals #:max-depth 2 #:verbosity 0
           #:verbose-eval #f))

  (test-case "a named evaluation set does not name a model that is trained on unnamed data"
    (define unnamed (dmatrix rows #:labels ys))
    (define refused #rx"^train: X does not have the model's feature names.*given: #f")
    (for ([convert (in-list converters)])
      (define named (dmatrix (convert rows names) #:labels ys))
      (define evals (list (cons "v" named)))
      (check-exn refused (lambda () (fit unnamed #:evals evals)))
      (check-exn refused (lambda () (fit rows #:labels ys #:evals evals)))
      (check-exn refused (lambda () (fit unnamed #:evals (cons (cons "u" unnamed) evals))))
      (check-equal? (booster-feature-names (fit unnamed #:rounds 0 #:evals evals)) names)
      (check-equal? (booster-feature-names (fit named #:evals evals)) names)))

  (test-case "data without rows does not name a model"
    (define dm (dmatrix rows #:labels ys))
    (for ([X (in-list (list (dataset-table names '(() ()))
                            (head (rows->dataframe rows names) 0)))])
      (define empty (dmatrix X #:labels '()))
      (check-equal? (dmatrix-feature-names empty) names)
      (define model (fit dm #:evals (list (cons "empty" empty))))
      (check-equal? (booster-feature-names model) '())
      (check-equal? (booster-feature-types model) '())))

  (test-case "a model keeps the feature types that it has"
    (define X (rows->table rows names))
    (define (typed types) (dmatrix X #:labels ys #:feature-types types))
    (define model (fit (typed '("float" "q"))))
    (booster-update-one-iter! model 2 (typed '("q" "float")))
    (check-equal? (booster-feature-types model) '("float" "q")))

  (test-case "#:columns selects the names that the model's are compared with"
    (for ([convert (in-list converters)])
      (define X (convert (map cons ys rows) (cons "y" names)))
      (define model (fit X #:labels "y"))
      (for ([predict (in-list (list predict inplace-predict))]
            [who (in-list '(predict inplace-predict))])
        (check-exn (regexp (format "^~a: X does not have the model's feature names.*~a" who
                                   "given: '\\(\"b\" \"a\"\\)"))
                   (lambda () (predict model X #:columns '("b" "a"))))
        (check-equal? (predict model X #:columns names) (predict model rows)))))

  (test-case "a table's column is \"int\" when all its cells are integers"
    (define (type-of . cells)
      (first (dmatrix-feature-types (dmatrix (dataset-table '("n") (list cells))))))
    (check-equal? (type-of 1 2 3) "int")
    (check-equal? (type-of dataset-missing 2 dataset-missing) "int")
    (check-equal? (type-of 1 2.5 3.5) "float")
    (check-equal? (type-of 1 2 3.0) "float")
    (check-equal? (type-of dataset-missing 1 2.5) "float")
    (check-equal? (type-of dataset-missing) "float")
    (define halves (dataset-table '("n") '((1 2.5 3.5 4.5))))
    (define stump (train halves #:labels '(0 0 0 9) #:rounds 1 #:max-depth 1 #:verbosity 0))
    (check-regexp-match #rx"n<4\\.5" (first (booster-dump stump))))

  (test-case "a booster takes names before it has features, and an empty list clears them"
    (define b (booster))
    (booster-set-feature-names! b names)
    (check-equal? (booster-feature-names b) names)
    (check-exn #rx"name \"a\" is there twice" (lambda () (booster-set-feature-names! b '("a" "a"))))
    (check-exn #rx"booster-set-feature-names!: contract violation"
               (lambda () (booster-set-feature-names! b #f)))
    (check-equal? (booster-feature-names b) names)
    (booster-set-feature-names! b '())
    (check-equal? (booster-feature-names b) '()))

  (test-case "a name with a NUL, which XGBoost would cut short, is refused"
    (define cut '("a\0x" "b\0y"))
    ;; An old Polars, as in flake.nix, cuts the names itself.
    (define df
      (dataframe (for/list ([name (in-list cut)] [x (in-list '(1.0 2.0))])
                   (series (list x) #:name name))))
    (check-exn #rx"\"a\\\\u0000x\" has a NUL.*the #:feature-names argument of"
               (lambda () (dmatrix rows #:feature-names cut)))
    (check-exn #rx"\"a\\\\u0000x\" has a NUL.*the names argument of"
               (lambda () (dmatrix-set-feature-names! (dmatrix rows) cut)))
    (define model (fit rows #:labels ys))
    (check-exn #rx"^booster-set-feature-names!: .*\"a\\\\u0000x\" has a NUL"
               (lambda () (booster-set-feature-names! model cut)))
    (check-equal? (booster-feature-names model) '())
    (for ([X (in-list (cons (dataset-table cut '((1.0) (2.0)))
                            (if (equal? (dataframe-names df) cut) (list df) '())))])
      (check-exn #rx"^dmatrix: X has a column whose name has a NUL.*column: \"a\\\\u0000x\""
                 (lambda () (dmatrix X)))
      (check-exn #rx"^train: X has a column whose name has a NUL"
                 (lambda () (train X #:labels '(1.0))))
      (check-equal? (dmatrix-feature-names (dmatrix X #:feature-names names)) names))))
