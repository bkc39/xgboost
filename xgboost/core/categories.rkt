#lang racket/base

;; Categorical features: which a matrix or a model has, the categories of their
;; codes, and the reading of columns as codes.

(require ffi/vector
         (only-in json jsexpr->string)
         (only-in polars series->vector series?)
         (only-in racket/dict dict-ref in-dict)
         (only-in racket/flonum ->fl fl->exact-integer fl=)
         (only-in racket/list check-duplicates filter-not indexes-of take)
         (only-in racket/match match match* match-define)
         (only-in racket/math nan?)
         (only-in racket/set list->seteqv set-member?)
         (only-in racket/symbol symbol->immutable-string)
         (prefix-in foreign: "../foreign.rkt")
         (prefix-in foreign: (only-in "../foreign/booster/derived.rkt" booster-derived))
         (prefix-in foreign: (only-in "../foreign/dmatrix/ops.rkt" dmatrix->csr))
         (only-in "../foreign/structs.rkt" dmatrix-impl-categories)
         (only-in "booster.rkt" read-attribute)
         "input.rkt")

(provide (struct-out coding)
         booster-categories
         categories-attribute
         category-list?
         check-column-codes
         check-csc-codes
         check-csr-codes
         check-dense-codes
         check-matrix-codes
         dmatrix-categories
         entry-name
         matrix-coding
         model-coding
         read-data
         set-categories!
         types->codes
         uncoded)

;; features: the indexes of the categorical features, ascending; categories: a list of
;; pairs of such an index and its categories, in the order of their codes. Only
;; `features` has a feature whose categories are not known. `tables` is '(), or has a
;; hash from category to code for each of `categories`.
(struct coding (features categories tables))

(define uncoded (coding '() '() '()))

(define (types->codes types)
  (indexes-of (or types '()) "c"))

(define (codes->types codes ncol)
  (for/list ([j (in-range ncol)])
    (if (memv j codes) "c" "float")))

(define (code-table categories)
  (for/hash ([category (in-list categories)] [code (in-naturals)])
    (values category (->fl code))))

(define (matrix-coding dm)
  (coding (types->codes (foreign:dmatrix-get-feature-info dm "feature_type"))
          (dmatrix-impl-categories dm)
          '()))

;; XGBoost gets codes only, so a model has the categories in an attribute:
;; {"categories":[[0,["Brown","Polar"]],[2,[10,20]]],"version":1}
(define categories-attribute "xgboost-rkt:categories")

(define (set-categories! b categories)
  (define entries
    (for/list ([(j names) (in-dict categories)])
      (list j names)))
  (foreign:booster-set-attr! b
                             categories-attribute
                             (jsexpr->string (hasheq 'version 1 'categories entries)
                                             #:encode 'all)))

(define (category-list? v)
  (and (list? v)
       (or (andmap string? v) (andmap exact-integer? v))
       (<= (length v) code-limit)
       (not (check-duplicates v))))

;; Parsed once for a model, as long as it does not change.
(define (model-coding who b)
  (define (derive)
    (define features (types->codes (foreign:booster-get-feature-info b "feature_type")))
    (define text (foreign:booster-get-attr b categories-attribute))
    (define categories (if text (parse-categories who text features) '()))
    (define tables
      (for/list ([(j own) (in-dict categories)])
        (cons j (code-table own))))
    (coding features categories tables))
  (foreign:booster-derived b derive))

(define (parse-categories who text categorical)
  (define (damaged problem)
    (raise-arguments-error who
                           (string-append "the model's attribute " categories-attribute " " problem)
                           "value" text))
  (match (read-attribute text)
    [(hash* ['version 1]
            ['categories (list (list (? exact-nonnegative-integer? features)
                                     (? category-list? categories))
                               ...)])
     (unless (or (null? features) (apply < features))
       (damaged "has a feature twice, or not in order"))
     (unless (for/and ([j (in-list features)]) (memv j categorical))
       (damaged "has categories of a feature that is not categorical"))
     (for/list ([j (in-list features)] [own (in-list categories)])
       (cons j (map ->category own)))]
    [_ (damaged "is not one that this version of the package can read")]))

(define (with-names categories names)
  (for/list ([(j own) (in-dict categories)])
    (cons (if (< j (length names)) (list-ref names j) (format "f~a" j))
          own)))

(define (dmatrix-categories dm)
  (with-names (dmatrix-impl-categories dm)
              (foreign:dmatrix-get-feature-info dm "feature_name")))

(define (booster-categories b #:who [who 'booster-categories])
  (with-names (coding-categories (model-coding who b))
              (foreign:booster-get-feature-info b "feature_name")))

;; -> for each cell a number by its first appearance, or #f if it is missing; and
;; the distinct cells in the order of these.
(define (number-cells column)
  (define cells (if (series? column) (series->vector column) column))
  (define numbers (make-hash))
  (define numbered
    (for/vector #:length (vector-length cells) ([cell (in-vector cells)])
      (and (not (missing? cell))
           (hash-ref! numbers cell (lambda () (hash-count numbers))))))
  (define distinct (make-vector (hash-count numbers)))
  (for ([(cell number) (in-hash numbers)])
    (vector-set! distinct number (->category cell)))
  (values numbered (vector->list distinct)))

;; table: a hash from category to code. -> an f32vector.
(define (cell-codes numbered distinct table)
  (define distinct-codes
    (for/vector ([cell (in-list distinct)]) (hash-ref table cell +nan.0)))
  (define codes (make-f32vector (vector-length numbered)))
  (for ([number (in-vector numbered)] [i (in-naturals)])
    (f32vector-set! codes i (if number (vector-ref distinct-codes number) +nan.0)))
  codes)

(define (learn-column s name cells type #:most [most code-limit])
  (unless (memq (column-kind type) '(text integer missing))
    (refuse s "has a categorical column that is neither text nor integers"
            "column" name
            "type" type))
  (define-values (numbered distinct) (number-cells cells))
  (define categories
    (match* (type (column-kind type))
      [((cons 'enum declared) _) (map symbol->immutable-string declared)]
      [(_ 'integer) (sort distinct <)]
      [(_ _) (sort distinct string<?)]))
  (define n (length categories))
  (when (> n most)
    (refuse s "has a column with more categories than XGBoost allows"
            "column" name
            "categories" n
            "most" most))
  (coded (cell-codes numbered distinct (code-table categories)) categories))

(define (recode-column s name cells type categories table unseen-category)
  (define kind (column-kind type))
  (define expected
    (match categories
      ['() 'missing]
      [(cons (? string?) _) 'text]
      [_ 'integer]))
  (unless (or (eq? kind 'missing)
              (eq? kind expected)
              (and (eq? expected 'missing) (memq kind '(text integer))))
    (refuse s "has a column of another type than its categories"
            "column" name
            "type" type
            "categories" categories))
  (define-values (numbered distinct) (number-cells cells))
  (define unseen
    (filter-not (lambda (cell) (hash-has-key? table cell)) distinct))
  (unless (or (null? unseen) (eq? unseen-category 'missing))
    (refuse s
            (string-append "has a column with values that are not among its categories; "
                           "#:unseen-category 'missing makes them missing")
            "column" name
            "values" (if (> (length unseen) 5) (append (take unseen 5) '(...)) unseen)))
  (coded (cell-codes numbered distinct table) categories))

(define (as-coded features unseen-category)
  (match-define (coding categorical categories tables) features)
  (define categories-by-feature (make-immutable-hasheqv categories))
  (define tables-by-feature (make-immutable-hasheqv tables))
  (lambda (s j name cells type)
    (define kind (column-kind type))
    (define own (hash-ref categories-by-feature j #f))
    (cond
      [own
       (define table (or (hash-ref tables-by-feature j #f) (code-table own)))
       (recode-column s name cells type own table unseen-category)]
      [(memv j categorical)
       (when (memq kind '(text boolean other))
         (refuse s
                 "has a column that is not of codes, and the categories of the codes are not known"
                 "column" name
                 "type" type))
       (coded #f #f)]
      [(eq? kind 'text)
       (refuse s "has a column that is not numeric, where the model has numbers"
               "column" name
               "type" type)]
      [else #f])))

(define (entry-name entry)
  (column-name->string (if (pair? entry) (car entry) entry)))

(define (as-requested categorical features unseen-category)
  (define read-as-coded (as-coded features unseen-category))
  (lambda (s j name cells type)
    (define entry
      (and (list? categorical)
           (findf (lambda (candidate) (equal? (entry-name candidate) name)) categorical)))
    (define text? (eq? (column-kind type) 'text))
    (cond
      [(pair? entry)
       (define categories (map ->category (cdr entry)))
       (recode-column s name cells type categories (code-table categories) unseen-category)]
      [(assv j (coding-categories features)) (read-as-coded s j name cells type)]
      [(or entry (and text? (eq? categorical #t))) (learn-column s name cells type)]
      [(and text? (not (memv j (coding-features features))))
       (refuse s
               (string-append "has a column that is not numeric; #:categorical #t makes it a feature, "
                              "#:columns leaves it out")
               "column" name
               "type" type)]
      [else (read-as-coded s j name cells type)])))

;; Reads X as `features` say its columns are, and, with #:requested, as #:categorical
;; asks for. An X without column names has the codes of its categorical features.
(define (read-data s X features
                   #:requested [categorical 'none]
                   #:unseen-category unseen-category
                   #:ncol ncol
                   #:columns columns
                   #:exclude excluded
                   #:missing missing)
  (define read-column
    (if (eq? categorical 'none)
        (as-coded features unseen-category)
        (as-requested categorical features unseen-category)))
  (define data
    (data->dense s X
                 #:ncol ncol
                 #:columns columns
                 #:exclude excluded
                 #:missing missing
                 #:code-column (lambda (j name cells type) (read-column s j name cells type))))
  (define code-features (coding-features features))
  (check-dense-codes s data code-features)
  (if (or (dense-types data) (null? code-features))
      data
      (struct-copy dense data [types (codes->types code-features (dense-ncol data))])))

;; `most` has, for a feature that is given its bins, the last code with a bin: XGBoost
;; would take a later one for that.
(define (check-code s feature j row x marker most [categories #f])
  (cond
    [(or (nan? x) (fl= x marker)) (void)]
    [(not (code? x))
     (refuse s "has a code that is not an integer from 0 to 16777215"
             "feature" feature
             "row" row
             "code" x)]
    [(<= x (hash-ref most j +inf.0)) (void)]
    [else
     (define-values (field value)
       (if categories
           (values "category" (list-ref categories (fl->exact-integer x)))
           (values "code" x)))
     (refuse s "has a category that the rows of #:ref do not have; use a dmatrix for this data"
             "feature" feature
             "row" row
             field value)]))

(define no-limits (hasheqv))

(define (check-dense-codes s data codes #:most [most no-limits])
  (match-define (dense values nrow ncol names _types categories marker) data)
  (for* ([j (in-list codes)]
         [own (in-value (dict-ref categories j #f))]
         #:unless (and own (not (hash-has-key? most j)))
         [row (in-range nrow)])
    (check-code s (if names (list-ref names j) j) j row
                (f32vector-ref values (+ (* row ncol) j)) marker most own)))

(define (check-column-codes s columns codes missing #:most [most no-limits])
  (define marker (missing->flonum missing))
  (for* ([j (in-list codes)]
         [column (in-value (list-ref columns j))]
         [row (in-range (f32vector-length column))])
    (check-code s j j row (f32vector-ref column row) marker most)))

;; What XGBoost refuses is left to it.
(define (sound-offsets? indptr n)
  (define last (sub1 (u64vector-length indptr)))
  (and (zero? (u64vector-ref indptr 0))
       (= (u64vector-ref indptr last) n)
       (for/and ([i (in-range last)])
         (<= (u64vector-ref indptr i) (u64vector-ref indptr (add1 i))))))

(define (check-csr-codes s indptr indices values codes missing #:most [most no-limits])
  (define marker (missing->flonum missing))
  (define code-features (list->seteqv codes))
  (when (and (pair? codes) (sound-offsets? indptr (f32vector-length values)))
    (for* ([row (in-range (sub1 (u64vector-length indptr)))]
           [k (in-range (u64vector-ref indptr row) (u64vector-ref indptr (add1 row)))])
      (define j (u32vector-ref indices k))
      (when (set-member? code-features j)
        (check-code s j j row (f32vector-ref values k) marker most)))))

(define (check-csc-codes s indptr indices values codes missing #:most [most no-limits])
  (define marker (missing->flonum missing))
  (when (and (pair? codes) (sound-offsets? indptr (f32vector-length values)))
    (for* ([j (in-list codes)]
           [k (in-range (u64vector-ref indptr j) (u64vector-ref indptr (add1 j)))])
      (check-code s j j (u32vector-ref indices k) (f32vector-ref values k) marker most))))

(define (check-matrix-codes s dm codes)
  (unless (null? codes)
    (define-values (indptr indices values) (foreign:dmatrix->csr dm #:who (subject-who s)))
    (check-csr-codes s indptr indices values codes +nan.0)))

(module+ test
  (require (only-in racket/list range)
           rackunit)

  (test-case "a column has at most as many categories as XGBoost has codes"
    (check-eqv? code-limit (expt 2 24))
    (define s (subject 'dmatrix "X" '()))
    (for ([(cells type) (in-dict `((,(vector 7 8 7 9) . integer) (,(vector "a" "c" "b") . string)))])
      (define (learn most) (learn-column s "n" cells type #:most most))
      (check-equal? (length (coded-categories (learn 3))) 3)
      (check-exn #rx"^dmatrix: X has a column with more categories .*categories: 3.*most: 2"
                 (lambda () (learn 2))))
    (check-true (category-list? (range 3)))
    (check-false (category-list? (range (add1 code-limit))))))
