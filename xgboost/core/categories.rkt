#lang racket/base

;; Categorical features: which a matrix or a model has, the categories of their
;; codes, and the reading of columns as codes.

(require ffi/vector
         (only-in json jsexpr->string read-json)
         (only-in polars dtype series->vector series?)
         (only-in racket/dict dict-values in-dict)
         (only-in racket/flonum ->fl fl=)
         (only-in racket/list check-duplicates take)
         (only-in racket/match match match* match-define)
         (only-in racket/math nan?)
         (only-in racket/set list->seteqv set-member?)
         (only-in racket/symbol symbol->immutable-string)
         (prefix-in foreign: "../foreign.rkt")
         (prefix-in foreign: (only-in "../foreign/dmatrix/ops.rkt" dmatrix->csr))
         (only-in "../foreign/structs.rkt" dmatrix-impl-categories)
         "input.rkt")

(provide (struct-out coding)
         booster-categories
         category-list?
         check-column-codes
         check-csc-codes
         check-csr-codes
         check-matrix-codes
         dmatrix-categories
         entry-name
         matrix-coding
         model-coding
         read-data
         set-categories!
         types->codes
         uncoded)

;; codes: the indexes of the categorical features, ascending; categories: a list of
;; pairs of such an index and its categories, in the order of their codes. Only
;; `codes` has a feature whose categories are not known.
(struct coding (codes categories))

(define uncoded (coding '() '()))

(define (types->codes types)
  (for/list ([type (in-list (or types '()))]
             [j (in-naturals)]
             #:when (equal? type "c"))
    j))

(define (codes->types codes ncol)
  (for/list ([j (in-range ncol)])
    (if (memv j codes) "c" "float")))

(define (matrix-coding dm)
  (coding (types->codes (foreign:dmatrix-get-feature-info dm "feature_type"))
          (dmatrix-impl-categories dm)))

;; XGBoost 3.0 does not keep categories, so a model has them in an attribute:
;; {"version":1,"categories":[[0,["Brown","Polar"]],[2,[10,20]]]}
(define attribute "xgboost-rkt:categories")

(define (set-categories! b categories)
  (define entries
    (for/list ([(j names) (in-dict categories)])
      (list j names)))
  (foreign:booster-set-attr! b
                             attribute
                             (string-append "{\"version\":1,\"categories\":"
                                            (jsexpr->string entries #:encode 'all)
                                            "}")))

(define (category-list? v)
  (and (list? v)
       (or (andmap string? v) (andmap exact-integer? v))
       (<= (length v) code-limit)
       (not (check-duplicates v))))

(define (model-coding who b)
  (define codes (types->codes (foreign:booster-get-feature-info b "feature_type")))
  (define text (foreign:booster-get-attr b attribute))
  (coding codes (if text (parse-categories who text codes) '())))

(define (parse-categories who text codes)
  (define (damaged problem)
    (raise-arguments-error who
                           (string-append "the model's attribute " attribute " " problem)
                           "value" text))
  (define in (open-input-string text))
  (define value+end
    (with-handlers ([exn:fail:read? values])
      (list (read-json in) (read-json in))))
  (match value+end
    [(list (hash* ['version 1]
                  ['categories (list (list (? exact-nonnegative-integer? features)
                                           (? category-list? categories))
                                     ...)])
           (? eof-object?))
     (unless (or (null? features) (apply < features))
       (damaged "has a feature twice, or not in order"))
     (unless (for/and ([j (in-list features)]) (memv j codes))
       (damaged "has categories of a feature that is not categorical"))
     (map cons features categories)]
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

(define (->category cell)
  (cond
    [(symbol? cell) (symbol->immutable-string cell)]
    [(string? cell) (string->immutable-string cell)]
    [else cell]))

;; -> for each cell a number by its first appearance, or #f if it is missing; and
;; the distinct cells in the order of these.
(define (number-cells cells)
  (define numbers (make-hash))
  (define numbered
    (for/vector #:length (vector-length cells) ([cell (in-vector cells)])
      (and (not (missing? cell))
           (hash-ref! numbers cell (lambda () (hash-count numbers))))))
  (define distinct (make-vector (hash-count numbers)))
  (for ([(cell number) (in-hash numbers)])
    (vector-set! distinct number (->category cell)))
  (values numbered (vector->list distinct)))

;; categories-of: the distinct cells -> the categories.
(define (code-column s name cells unseen-category categories-of)
  (when (and (series? cells) (eq? (column-kind (dtype cells)) 'text))
    (refuse s "has a Polars text column, whose categories this version cannot read"
            "column" name))
  (define-values (numbered distinct)
    (number-cells (if (series? cells) (series->vector cells) cells)))
  (define categories (categories-of distinct))
  (define codes
    (for/hash ([category (in-list categories)] [code (in-naturals)])
      (values category (->fl code))))
  (define unseen
    (for/list ([cell (in-list distinct)] #:unless (hash-has-key? codes cell)) cell))
  (unless (or (null? unseen) (eq? unseen-category 'missing))
    (refuse s
            (string-append "has a column with values that are not among its categories; "
                           "#:unseen-category 'missing makes them missing")
            "column" name
            "values" (if (> (length unseen) 5) (append (take unseen 5) '(...)) unseen)))
  (define distinct-codes
    (for/vector ([cell (in-list distinct)]) (hash-ref codes cell +nan.0)))
  (define out (make-f32vector (vector-length numbered)))
  (for ([number (in-vector numbered)] [i (in-naturals)])
    (f32vector-set! out i (if number (vector-ref distinct-codes number) +nan.0)))
  (coded out categories))

(define (learn-column s name cells type)
  (define (categories-of distinct)
    (match* (type (column-kind type))
      [((cons 'enum declared) _) (map symbol->immutable-string declared)]
      [(_ 'integer) (sort distinct <)]
      [(_ _) (sort distinct string<?)]))
  (unless (memq (column-kind type) '(text integer missing))
    (refuse s "has a categorical column that is neither text nor integers"
            "column" name
            "type" type))
  (define column (code-column s name cells 'error categories-of))
  (define n (length (coded-categories column)))
  (when (> n code-limit)
    (refuse s "has a column with more categories than XGBoost allows"
            "column" name
            "categories" n
            "most" code-limit))
  column)

(define (recode-column s name cells type categories unseen-category)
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
  (code-column s name cells unseen-category (lambda (_distinct) categories)))

;; Reads a column as the features of a model or of the training data are.
(define ((as-coded features unseen-category) s j name cells type)
  (define kind (column-kind type))
  (cond
    [(assv j (coding-categories features))
     => (lambda (entry) (recode-column s name cells type (cdr entry) unseen-category))]
    [(memv j (coding-codes features))
     (when (memq kind '(text boolean other))
       (refuse s "has a column that is not of codes, and the categories of the codes are not known"
               "column" name
               "type" type))
     (coded #f #f)]
    [(eq? kind 'text)
     (refuse s "has a column that is not numeric, where the model has numbers"
             "column" name
             "type" type)]
    [else #f]))

(define (entry-name entry)
  (column-name->string (if (pair? entry) (car entry) entry)))

;; Reads a column as #:categorical says, or as `as-coded` where it says nothing.
(define ((as-requested categorical features unseen-category) s j name cells type)
  (define entry
    (and (list? categorical)
         (for/first ([candidate (in-list categorical)]
                     #:when (equal? (entry-name candidate) name))
           candidate)))
  (define text? (eq? (column-kind type) 'text))
  (cond
    [(pair? entry) (recode-column s name cells type (cdr entry) unseen-category)]
    [(assv j (coding-categories features))
     ((as-coded features unseen-category) s j name cells type)]
    [(or entry (and text? (eq? categorical #t))) (learn-column s name cells type)]
    [(and text? (not (memv j (coding-codes features))))
     (refuse s
             (string-append "has a column that is not numeric; #:categorical #t makes it a feature, "
                            "#:columns leaves it out")
             "column" name
             "type" type)]
    [else ((as-coded features unseen-category) s j name cells type)]))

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
  (define codes (coding-codes features))
  (check-dense-codes s data codes)
  (if (or (dense-types data) (null? codes))
      data
      (struct-copy dense data [types (codes->types codes (dense-ncol data))])))

(define (valid-code? x marker)
  (or (code? x) (nan? x) (fl= x marker)))

(define (refuse-code s feature row x)
  (refuse s "has a code that is not an integer from 0 to 16777215"
          "feature" feature
          "row" row
          "code" x))

(define (check-dense-codes s data codes)
  (match-define (dense values nrow ncol names _types categories marker) data)
  (for* ([j (in-list codes)]
         #:unless (assv j categories)
         [row (in-range nrow)])
    (define x (f32vector-ref values (+ (* row ncol) j)))
    (unless (valid-code? x marker)
      (refuse-code s (if names (list-ref names j) j) row x))))

(define (check-column-codes s columns codes missing)
  (define marker (missing->flonum missing))
  (for* ([j (in-list codes)]
         [column (in-value (list-ref columns j))]
         [row (in-range (f32vector-length column))])
    (define x (f32vector-ref column row))
    (unless (valid-code? x marker)
      (refuse-code s j row x))))

;; These two read `indptr` as it is, so XGBoost must have accepted it before.
(define (check-csr-codes s indptr indices values codes missing)
  (define marker (missing->flonum missing))
  (define coded (list->seteqv codes))
  (unless (null? codes)
    (for* ([row (in-range (sub1 (u64vector-length indptr)))]
           [k (in-range (u64vector-ref indptr row) (u64vector-ref indptr (add1 row)))])
      (define j (u32vector-ref indices k))
      (define x (f32vector-ref values k))
      (unless (or (valid-code? x marker) (not (set-member? coded j)))
        (refuse-code s j row x)))))

(define (check-csc-codes s indptr indices values codes missing)
  (define marker (missing->flonum missing))
  (for* ([j (in-list codes)]
         [k (in-range (u64vector-ref indptr j) (u64vector-ref indptr (add1 j)))])
    (define x (f32vector-ref values k))
    (unless (valid-code? x marker)
      (refuse-code s j (u32vector-ref indices k) x))))

(define (check-matrix-codes s dm codes)
  (unless (null? codes)
    (define-values (indptr indices values) (foreign:dmatrix->csr dm #:who (subject-who s)))
    (check-csr-codes s indptr indices values codes +nan.0)))
