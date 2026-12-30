#lang racket/base

;; The table of a model's trees: a walk through it reaches XGBoost's leaves, and it is the
;; table of Python's `trees_to_dataframe`.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector f32vector->list f32vector-ref)
           (only-in polars
                    column-names
                    dataframe
                    dtype
                    height
                    polars-null
                    polars-null?
                    ref
                    series
                    series->list)
           (only-in racket/dict dict-ref)
           (only-in racket/list count flatten group-by index-of make-list)
           (only-in racket/match == match-define match-lambda)
           (only-in racket/sandbox call-with-limits)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           (only-in "estimator-data.rkt" booster-of copies)
           (only-in "python-fixture.rkt"
                    fixture-ref
                    fixture-value
                    read-tree-fixture
                    tree-fixture-names)
           (only-in "refusal.rkt" refused))

  (define columns
    '("Tree" "Target" "Node" "ID" "Feature" "Split" "Yes" "No" "Missing" "Gain" "Cover" "Category"))

  (define (cells table name)
    (series->list (ref table name)))

  (define (sometimes i value)
    (if (zero? (modulo i 7)) polars-null value))

  (define rows 240)
  (define whole (for/list ([i (in-range rows)]) (sometimes i (- (modulo (* 13 i) 41) 20))))
  (define real (for/list ([i (in-range rows)]) (sometimes (+ i 3) (sin (* 1.7 i)))))
  (define cut
    (for/list ([i (in-range rows)])
      (sometimes (+ i 5) (list-ref '("Fair" "Good" "Ideal" "Rare") (modulo (* 5 i) 4)))))
  (define X
    (dataframe (list (series whole #:name "whole") (series real #:name "real")
                     (series cut #:name "cut"))))
  (define y
    (for/list ([a (in-list whole)] [b (in-list real)] [c (in-list cut)])
      (+ (if (polars-null? a) 3 (* 0.3 a))
         (if (polars-null? b) 1 (* 4 b))
         (case c [("Good") 5] [("Rare") -2] [else 0]))))
  (define classes (for/list ([i (in-range rows)]) (modulo (quotient i 5) 3)))

  (define (fit labels . params)
    (train X #:labels labels #:categorical #t #:rounds 6 #:max-depth 4 #:params params
           #:verbosity 0))

  (define models
    (list (cons "gbtree" (fit y))
          (cons "dart" (fit y '(booster . "dart") '(rate_drop . 0.5) '(one_drop . 1)))
          (cons "classes and a forest"
                (fit classes '(objective . "multi:softprob") '(num_class . 3)
                     '(num_parallel_tree . 2) '(subsample . 0.7)))
          (cons "two labels for each row and a forest"
                (fit (map list y (reverse y)) '(num_parallel_tree . 2) '(subsample . 0.7)))
          (cons "a list of quantiles"
                (fit y '(objective . "reg:quantileerror") '(quantile_alpha . (0.1 0.5 0.9))))
          (cons "two parameters of a distribution" (fit y '(objective . "reg:normal")))
          (cons "leaves only" (fit y '(gamma . 1e12)))))

  (define (single x)
    (f32vector-ref (f32vector (real->double-flonum x)) 0))

  ;; For each row of X, the node and the Gain of the leaf it reaches in each tree.
  (define (walk model table)
    (match-define (list ids features splits yes no missing gains nodes codes)
      (for/list ([name (in-list '("ID" "Feature" "Split" "Yes" "No" "Missing" "Gain" "Node"
                                       "Category"))])
        (cells table name)))
    (define by-id
      (for/hash ([id (in-list ids)] [feature (in-list features)] [split (in-list splits)]
                 [yes (in-list yes)] [no (in-list no)] [missing (in-list missing)]
                 [gain (in-list gains)] [node (in-list nodes)] [codes (in-list codes)])
        (values id (list feature split yes no missing gain node codes))))
    (define categories (dict-ref (booster-categories model) "cut"))
    (define trees (add1 (apply max (cells table "Tree"))))
    (for/list ([a (in-list whole)] [b (in-list real)] [c (in-list cut)])
      (define row (hash "whole" a "real" b "cut" c))
      (for/list ([tree (in-range trees)])
        (let loop ([id (format "~a-0" tree)])
          (match-define (list feature split yes no missing gain node codes) (hash-ref by-id id))
          (define value (hash-ref row feature #f))
          (cond
            [(equal? feature "Leaf") (cons node gain)]
            [(polars-null? value) (loop missing)]
            [(polars-null? codes) (loop (if (< (single value) (single split)) yes no))]
            [(memv (index-of categories value) codes) (loop yes)]
            [else (loop no)])))))

  (for ([entry (in-list models)])
    (match-define (cons name model) entry)
    (define table (trees->dataframe model))
    (test-case name
      (check-equal? (column-names table) columns)
      (check-equal? (for/list ([column (in-list columns)]) (dtype (ref table column)))
                    '(int64 int64 int64 string string float64 string string string float64 float64
                            (list int64)))
      (test-case "a row that follows Yes, No and Missing ends in the leaf that XGBoost gives it"
        (check-equal? (for/list ([row (in-list (walk model table))]) (map car row))
                      (for/list ([row (in-list (predict model X #:output 'leaf))])
                        (map inexact->exact (flatten row)))))
      (test-case "as many trees as booster-dump, each with one more leaf than splits"
        (define trees (group-by car (map cons (cells table "Tree") (cells table "Feature"))))
        (check-equal? (length trees) (length (booster-dump model)))
        (for ([tree (in-list trees)])
          (define leaves (count (match-lambda [(cons _ feature) (equal? feature "Leaf")]) tree))
          (check-equal? (length tree) (sub1 (* 2 leaves)))))
      (test-case "the importances of booster-feature-score are sums over the table"
        (for ([type (in-list '("weight" "total_gain" "total_cover"))]
              [column (in-list '(#f "Gain" "Cover"))])
          (define scores (booster-feature-score model #:importance-type type))
          (for ([feature (in-list (hash-ref scores 'features))]
                [score (in-list (f32vector->list (hash-ref scores 'scores)))])
            (define total
              (for/sum ([own (in-list (cells table "Feature"))]
                        [value (in-list (if column (cells table column) (cells table "Tree")))]
                        #:when (equal? own feature))
                (if column value 1)))
            (check-= (/ total score) 1 1e-6))))
      (test-case "making it changes nothing"
        (define before (booster->model-bytes model))
        (trees->dataframe model)
        (check-equal? (booster->model-bytes model) before))))

  (test-case "the leaves of a row add up to its margin, but for the first score"
    (define model (dict-ref models "gbtree"))
    (define rests
      (for/list ([row (in-list (walk model (trees->dataframe model)))]
                 [margin (in-list (predict model X #:output 'margin))])
        (- margin (apply + (map cdr row)))))
    (check-= (apply max rests) (apply min rests) 1e-4))

  ;; The cells of a table by row, with #f for a null.
  (define (table-rows table)
    (define by-column
      (for/list ([name (in-list columns)])
        (for/list ([cell (in-list (cells table name))])
          (if (polars-null? cell) #f cell))))
    (apply map list by-column))

  (define (check-same-tables model others)
    (define expected (table-rows (trees->dataframe model)))
    (for ([other (in-list others)])
      (check-equal? (table-rows (trees->dataframe other)) expected)))

  (for ([name (in-list tree-fixture-names)])
    (test-case (format "Python's table: ~a" name)
      (define fixture (read-tree-fixture name))
      (define table
        (~> fixture (fixture-value 'model) string->bytes/utf-8 model-bytes->booster trees->dataframe))
      (check-equal? (column-names table) (fixture-ref fixture 'columns))
      (check-equal? (table-rows table) (fixture-ref fixture 'table))))

  (test-case "a fit has the table of its booster"
    (define queries (make-list 24 10))
    (for ([fit (in-list (list (xgb-regressor-fit X y #:categorical #t #:n-estimators 3)
                              (xgb-classifier-fit X classes #:categorical #t #:n-estimators 3)
                              (xgb-ranker-fit X classes #:group queries #:categorical #t
                                              #:n-estimators 3)
                              (xgb-rf-regressor-fit X y #:categorical #t #:n-estimators 3)))])
      (check-same-tables (booster-of fit) (list fit))))

  (test-case "a model has the same table after it is saved and loaded"
    (for ([entry (in-list models)])
      (match-define (cons _ model) entry)
      (check-same-tables model (copies model))))

  (define (dtypes table)
    (for/list ([name (in-list columns)]) (dtype (ref table name))))

  (test-case "a model without rounds has a table without rows"
    (define none (trees->dataframe (train X #:labels y #:categorical #t #:rounds 0)))
    (check-equal? (height none) 0)
    (check-equal? (column-names none) columns)
    (check-equal? (dtypes none) (dtypes (trees->dataframe (fit y)))))

  ;; A tree of depth 2, whose root splits on the first feature and the others on the second.
  (define (small-model #:names [names #f] . params)
    (train (dmatrix '((0 0) (0 1) (1 0) (1 1)) #:labels '(0 1 10 13) #:feature-names names)
           #:rounds 1
           #:params `((max_depth . 2) (base_score . 0) (min_child_weight . 0) (lambda . 0) ,@params)
           #:verbosity 0))

  (define (split-features model)
    (define table (trees->dataframe model))
    (for/list ([feature (in-list (cells table "Feature"))]
               [split (in-list (cells table "Split"))]
               #:unless (polars-null? split))
      feature))

  (test-case "a feature without a name is f and its number"
    (define model (small-model))
    (check-equal? (split-features model) '("f0" "f1" "f1"))
    (booster-set-feature-names! model '("first"))
    (check-equal? (split-features model) '("first" "f1" "f1")))

  (test-case "a name stays whole"
    (for ([names (in-list '(("a \"b\", c" "Leaf")
                            ("-Infinity, NaN" "\\\"-0E0")
                            ("Infinity" "NaN")
                            ("C:\\users" "\\ud83d")))])
      (match-define (list first second) names)
      (check-equal? (split-features (small-model #:names names)) (list first second second))))

  (test-case "a category or an attribute can have any text"
    (define kinds '("C:\\users" "b" "C:\\users" "\\ud83d"))
    (define model
      (train (dataframe (list (series kinds #:name "kind")))
             #:labels '(10 0 10 0)
             #:categorical #t
             #:rounds 1
             #:params '((max_depth . 1) (min_child_weight . 0))
             #:verbosity 0))
    (define codes
      (list (index-of (dict-ref (booster-categories model) "kind") "C:\\users")))
    (check-match (cells (trees->dataframe model) "Category")
                 (list (== codes) (? polars-null?) (? polars-null?)))
    (define table (table-rows (trees->dataframe model)))
    (booster-set-attr! model "\\ud83d" "C:\\users\\\"NaN")
    (check-equal? (table-rows (trees->dataframe model)) table))

  (test-case "an attribute of 10 MB takes less than 1 GB"
    (define model (small-model))
    (define table (table-rows (trees->dataframe model)))
    (booster-set-attr! model "long" (make-string 10000000 #\a))
    (check-equal? (call-with-limits #f 1024 (lambda () (table-rows (trees->dataframe model))))
                  table))

  ;; model: a small one. -> the same, whose first split and leaves are `numbers`.
  (define (with-numbers model numbers)
    (~> model
        (booster->model-bytes #:format "json")
        (regexp-replace #rx#"\"split_conditions\":[[][^]]*" _
                        (bytes-append #"\"split_conditions\":[" numbers))
        model-bytes->booster))

  (test-case "infinities, NaN and the sign of zero are those of the model"
    (define model (small-model '(max_depth . 1)))
    (check-match (~> model (with-numbers #"-0.5,Infinity,NaN") trees->dataframe (cells "Gain"))
                 (list _ +inf.0 +nan.0))
    (define table (trees->dataframe (with-numbers model #"-Infinity,-0.0,0.25")))
    (check-match (cells table "Gain") (list _ -0.0 0.25))
    (check-equal? (cells table "Split") (list -inf.0 polars-null polars-null)))

  (test-case "a model without trees, or no model, is refused"
    (refused contract trees->dataframe ("the model is linear and has no trees")
             (trees->dataframe (small-model '(booster . "gblinear"))))
    (refused contract trees->dataframe ("the model is not trained") (trees->dataframe (booster)))
    (for ([model (in-list (list "model.json" #f (booster-dump (small-model))))])
      (refused contract trees->dataframe ("expected a booster, or the result of a fit")
               (trees->dataframe model)))))
