#lang racket/base

;; Every input of the high-level API is read here, into f32vectors and u32vectors.

(require (only-in datasets/core
                  dataset-missing?
                  dataset-table-column
                  dataset-table-names
                  dataset-table-row-count
                  dataset-table?)
         ffi/vector
         (only-in polars
                  column-names
                  dataframe?
                  dtype
                  height
                  len
                  polars-null?
                  ref
                  series->f64vector
                  series->vector
                  series?)
         (only-in racket/flonum
                  ->fl
                  fl<
                  fl<=
                  fl=
                  flabs
                  flfloor
                  flsingle
                  flvector-length
                  flvector-ref
                  flvector?
                  in-flvector)
         (only-in racket/match match)
         (only-in racket/math infinite? nan?)
         (only-in racket/performance-hint define-inline)
         (only-in racket/symbol symbol->immutable-string)
         (only-in "../foreign/scan.rkt" f32vector-infinity-index))

(provide (struct-out coded)
         (struct-out dense)
         (struct-out subject)
         ->category
         cells->list
         check-columns
         check-values
         code-limit
         code?
         column-cells
         column-kind
         column-name->string
         column-name?
         counted
         data-names
         data-rows
         data->dense
         dataframe-column->f32vector
         feature-names
         first-row
         flat?
         integer-cells
         margins->f32vector
         missing->flonum
         missing?
         name-problem
         named-data?
         numbers-length
         numbers?
         refuse
         row-length
         row-values->f32vector
         row-values->u32vector
         row?
         rows?
         series->f32vector
         used-columns)

;; values: a row-major f32vector, in which NaN and `missing` are missing; names,
;; types: a list of strings, or #f; categories: as a `coding` has them.
(struct dense (values nrow ncol names types categories missing))

;; A categorical column. codes: an f32vector, or #f where the cells are the codes;
;; categories: a list in the order of the codes, or #f where none are known.
(struct coded (codes categories))

;; What an error is about: the public function, its argument, and fields that
;; say more about the argument, as the name of an evaluation set.
(struct subject (who what fields))

(define (refuse s problem . fields)
  (apply raise-arguments-error
         (subject-who s)
         (string-append (subject-what s) " " problem)
         (append fields (subject-fields s))))

;; "1 row", or "2 rows".
(define (counted n one more)
  (format "~a ~a" n (if (= n 1) one more)))

(define (flat? v)
  (or (f32vector? v) (flvector? v)))

(define (named-data? v)
  (or (dataset-table? v) (dataframe? v)))

(define (row? v)
  (or (list? v) (vector? v) (flat? v)))

(define (flat-length v)
  (if (f32vector? v) (f32vector-length v) (flvector-length v)))

(define (row-length row)
  (cond
    [(list? row) (length row)]
    [(vector? row) (vector-length row)]
    [else (flat-length row)]))

(define (numbers? v)
  (or (row? v) (series? v)))

(define (numbers-length xs)
  (cond
    [(series? xs) (len xs)]
    [(u32vector? xs) (u32vector-length xs)]
    [else (row-length xs)]))

(define (first-row rows)
  (if (list? rows) (car rows) (vector-ref rows 0)))

;; Sequences of cells, going by the first, rather than cells.
(define (rows? v)
  (and (or (pair? v) (and (vector? v) (positive? (vector-length v))))
       (row? (first-row v))))

(define (column-name? v)
  (or (string? v) (symbol? v)))

(define (column-name->string name)
  (if (symbol? name) (symbol->string name) name))

;; Why XGBoost cannot have a feature of this name, or #f.
(define (name-problem name)
  (cond
    [(regexp-match? #rx"[][<]" name) "has a [, ] or <"]
    [(regexp-match? #rx"\0" name) "has a NUL"]
    [else #f]))

(define (data-names X)
  (cond
    [(dataset-table? X) (dataset-table-names X)]
    [(dataframe? X) (column-names X)]
    [else #f]))

(define (data-rows X ncol)
  (cond
    [(dataset-table? X) (dataset-table-row-count X)]
    [(dataframe? X) (height X)]
    [(flat? X) (quotient (flat-length X) ncol)]
    [else (row-length X)]))

(define (feature-names X columns excluded)
  (if columns
      (map column-name->string columns)
      (for/list ([name (in-list (data-names X))]
                 #:unless (member name excluded))
        name)))

;; The columns that these arguments name, which are not features.
(define (used-columns . arguments)
  (map column-name->string (filter column-name? arguments)))

;; A table's column is a vector of cells, a DataFrame's a series.
(define (column-cells X name)
  (define column (column-name->string name))
  (if (dataset-table? X)
      (dataset-table-column X column)
      (ref X column)))

(define integer-dtypes '(int8 int16 int32 int64 uint8 uint16 uint32 uint64))

;; What a type of a table's column, or a dtype of a series, means for a feature.
(define (column-kind type)
  (match type
    [(or 'string 'categorical (cons 'enum _)) 'text]
    [(? (lambda (name) (memq name (cons 'integer integer-dtypes)))) 'integer]
    [(or 'real 'float32 'float64) 'real]
    [(or 'missing 'null) 'missing]
    ['boolean 'boolean]
    [_ 'other]))

(define (numeric? type)
  (not (memq (column-kind type) '(text other))))

;; The least magnitude that rounds to an infinite 32-bit float.
(define f32-overflow (->fl (* (- (expt 2 25) 1) (expt 2 103))))

(define (->category cell)
  (cond
    [(symbol? cell) (symbol->immutable-string cell)]
    [(string? cell) (string->immutable-string cell)]
    [else cell]))

(define (missing? cell)
  (or (dataset-missing? cell) (polars-null? cell)))

(define (cell->flonum cell)
  (cond
    [(flonum? cell) cell]
    [(real? cell) (real->double-flonum cell)]
    [(missing? cell) +nan.0]
    [else #f]))

(define not-real "has an element that is not a real number")
(define infinite-single "has an element that is infinite as a 32-bit float")

(define (missing->flonum missing)
  (flsingle (real->double-flonum missing)))

(define (for-each-cell proc cells)
  (cond
    [(list? cells) (for ([cell (in-list cells)] [i (in-naturals)]) (proc i cell))]
    [(vector? cells) (for ([cell (in-vector cells)] [i (in-naturals)]) (proc i cell))]
    [(f32vector? cells)
     (for ([i (in-range (f32vector-length cells))]) (proc i (f32vector-ref cells i)))]
    [(f64vector? cells)
     (for ([i (in-range (f64vector-length cells))]) (proc i (f64vector-ref cells i)))]
    [(u32vector? cells)
     (for ([i (in-range (u32vector-length cells))]) (proc i (u32vector-ref cells i)))]
    [else (for ([i (in-range (flvector-length cells))]) (proc i (flvector-ref cells i)))]))

(define (cells->list cells)
  (cond
    [(list? cells) cells]
    [(vector? cells) (vector->list cells)]
    [(f32vector? cells) (f32vector->list cells)]
    [(u32vector? cells) (u32vector->list cells)]
    [else (for/list ([cell (in-flvector cells)]) cell)]))

;; XGBoost's codes of categories.
(define code-limit (expt 2 24))

(define (code? x)
  (and (fl<= 0.0 x) (fl< x (->fl code-limit)) (fl= x (flfloor x))))

;; Data with infinities is legal where they are what is missing.
(define (infinities-missing? missing)
  (infinite? (missing->flonum missing)))

(define (check-infinities refuse-element vec missing)
  (define i (and (not (infinities-missing? missing)) (f32vector-infinity-index vec)))
  (when i
    (refuse-element infinite-single i (f32vector-ref vec i))))

(define (check-values s vec missing)
  (check-infinities (lambda (problem i cell) (refuse s problem "index" i "element" cell))
                    vec
                    missing))

(define (check-columns s columns missing)
  (for ([column (in-list columns)]
        [j (in-naturals)])
    (check-infinities (lambda (problem i cell)
                        (refuse s problem "row" i "column" j "element" cell))
                      column
                      missing)))

;; code-column: (index name cells type) -> a `coded`, or #f for a column of numbers.
(define (data->dense s X
                     #:ncol ncol
                     #:columns columns
                     #:exclude excluded
                     #:missing missing
                     #:code-column code-column)
  (cond
    [(named-data? X)
     (named-data->dense s X (feature-names X columns excluded) missing code-column)]
    [(flat? X) (flat->dense s X ncol missing)]
    [else (rows->dense s X missing)]))

;; -> (value-index row column cell), which writes one feature value.
(define (feature-writer out missing refuse-cell)
  (define any? (infinities-missing? missing))
  (lambda (at row column cell)
    (define x (cell->flonum cell))
    (cond
      [(not x) (refuse-cell not-real row column cell)]
      [(or (fl< (flabs x) f32-overflow) (nan? x) any?) (f32vector-set! out at x)]
      [else (refuse-cell infinite-single row column cell)])))

(define ((refuse-cell-of s) problem row column cell)
  (refuse s problem "row" row "column" column "element" cell))

(define (flat->dense s X ncol missing)
  (define refuse-cell (refuse-cell-of s))
  (define values
    (cond
      [(f32vector? X)
       (check-infinities (lambda (problem i cell)
                           (refuse-cell problem (quotient i ncol) (remainder i ncol) cell))
                         X
                         missing)
       X]
      [else
       (define out (make-f32vector (flvector-length X)))
       (define write! (feature-writer out missing refuse-cell))
       (for-each-cell (lambda (i cell) (write! i (quotient i ncol) (remainder i ncol) cell)) X)
       out]))
  (dense values (data-rows X ncol) ncol #f #f '() (missing->flonum missing)))

(define (rows->dense s X missing)
  (define nrow (row-length X))
  (define ncol (row-length (first-row X)))
  (define out (make-f32vector (* nrow ncol)))
  (for-each-cell-of-rows (feature-writer out missing (refuse-cell-of s)) s X ncol)
  (dense out nrow ncol #f #f '() (missing->flonum missing)))

;; proc: (index row column cell) -> any, the index row-major.
(define (for-each-cell-of-rows proc s rows ncol)
  (for-each-cell (lambda (i row)
                   (define cells (row-length row))
                   (unless (= cells ncol)
                     (refuse s "has a row that changed while it was read"
                             "row" i "cells" cells "columns" ncol))
                   (define start (* i ncol))
                   (for-each-cell (lambda (j cell) (proc (+ start j) i j cell)) row))
                 rows))

(define (numeric-cells s name cells type)
  (cond
    [(not (numeric? type))
     (refuse s "has a column that is not numeric" "column" name "type" type)]
    [(series? cells) (series->f64vector cells)]
    [else cells]))

(define (numeric-series->f64vector s series)
  (define type (dtype series))
  (if (numeric? type)
      (series->f64vector series)
      (refuse s "is not numeric" "type" type)))

;; A table's column has strings or numbers; an integer may stand among reals.
(define (cells-type cells)
  (define cell (for/first ([cell (in-vector cells)] #:unless (missing? cell)) cell))
  (cond
    [(not cell) 'missing]
    [(string? cell) 'string]
    [(and (exact-integer? cell)
          (for/and ([cell (in-vector cells)]) (or (exact-integer? cell) (missing? cell))))
     'integer]
    [else 'real]))

(define (number-type type)
  (case (column-kind type)
    [(boolean) "i"]
    [(integer) "int"]
    [else "float"]))

(define (named-data->dense s X names missing code-column)
  (define nrow (data-rows X #f))
  (define ncol (length names))
  (define out (make-f32vector (* nrow ncol)))
  (define write! (feature-writer out missing (refuse-cell-of s)))
  (define (write-numbers! j name cells type)
    (for-each-cell (lambda (i cell) (write! (+ (* i ncol) j) i name cell))
                   (numeric-cells s name cells type)))
  (define (write-codes! j codes)
    (for ([i (in-range nrow)])
      (f32vector-set! out (+ (* i ncol) j) (f32vector-ref codes i))))
  (define-values (types categories-by-column)
    (for/lists (_types _categories)
               ([name (in-list names)]
                [j (in-naturals)])
      (define cells (column-cells X name))
      (define type (if (series? cells) (dtype cells) (cells-type cells)))
      (match (code-column j name cells type)
        [#f
         (write-numbers! j name cells type)
         (values (number-type type) #f)]
        [(coded #f _)
         (write-numbers! j name cells type)
         (values "c" #f)]
        [(coded codes categories)
         (write-codes! j codes)
         (values "c" categories)])))
  (define categories
    (for/list ([own (in-list categories-by-column)]
               [j (in-naturals)]
               #:when own)
      (cons j own)))
  (define marker (missing->flonum missing))
  (define hides? (and (pair? categories) (code? marker)))
  (when hides?
    (hide-missing! out nrow ncol categories marker))
  (dense out nrow ncol names types categories (if hides? +nan.0 marker)))

;; XGBoost would take the code that equals `marker` for a missing cell, so NaN takes
;; the place of `marker` in the columns that are not coded.
(define (hide-missing! values nrow ncol categories marker)
  (for* ([j (in-range ncol)]
         #:unless (assv j categories)
         [at (in-range j (* nrow ncol) ncol)])
    (when (fl= (f32vector-ref values at) marker)
      (f32vector-set! values at +nan.0))))

(define (float-cells s v X)
  (define cells (if (column-name? v) (column-cells X v) v))
  (if (series? cells) (numeric-series->f64vector s cells) cells))

;; accept: 'finite, 'nonnegative (and finite), 'bound (not missing), or 'any.
(define (row-values->f32vector s v X accept)
  (define cells (float-cells s v X))
  (if (and (eq? accept 'any) (f32vector? cells))
      cells
      (cells->f32vector s cells accept)))

;; Why the number of a cell, or #f where it has none, is not accepted, or #f.
(define-inline (number-problem x accept)
  (cond
    [(not x) not-real]
    [(and (nan? x) (not (eq? accept 'any))) "has a missing value"]
    [(and (memq accept '(finite nonnegative)) (not (fl< (flabs x) f32-overflow))) infinite-single]
    [(and (eq? accept 'nonnegative) (fl< x 0.0)) "has a negative element"]
    [else #f]))

(define (cells->f32vector s cells accept)
  (define out (if (f32vector? cells) cells (make-f32vector (cells-length cells))))
  (for-each-cell
   (lambda (i cell)
     (define x (cell->flonum cell))
     (define problem (number-problem x accept))
     (cond
       [problem (refuse s problem "row" i "element" cell)]
       [(eq? out cells) (void)]
       [else (f32vector-set! out i x)]))
   cells)
  out)

;; Base margins: a number per row, all of them row by row, or rows of them.
(define (margins->f32vector s v X)
  (cond
    [(rows? v)
     (define outputs (row-length (first-row v)))
     (define out (make-f32vector (* (row-length v) outputs)))
     (define (write! at row output cell)
       (define x (cell->flonum cell))
       (define problem (number-problem x 'finite))
       (when problem
         (refuse s problem "row" row "output" output "element" cell))
       (f32vector-set! out at x))
     (for-each-cell-of-rows write! s v outputs)
     out]
    [else (row-values->f32vector s v X 'finite)]))

(define (cells-length cells)
  (if (f64vector? cells) (f64vector-length cells) (numbers-length cells)))

;; The cells of a query id or group size, or #f for a series of another type.
(define (integer-cells v X)
  (define cells (if (column-name? v) (column-cells X v) v))
  (cond
    [(not (series? cells)) cells]
    [(memq (dtype cells) integer-dtypes) (series->vector cells)]
    [else #f]))

(define (row-values->u32vector s v X #:nondecreasing? [nondecreasing? #f])
  (define cells
    (or (integer-cells v X)
        (refuse s "is not a series of integers")))
  (define out (make-u32vector (numbers-length cells)))
  (for-each-cell
   (lambda (i cell)
     (cond
       [(missing? cell) (refuse s "has a missing value" "row" i)]
       [(not (and (exact-nonnegative-integer? cell) (< cell (expt 2 32))))
        (refuse s "has an element that is not an integer from 0 to 4294967295"
                "row" i "element" cell)]
       [(and nondecreasing? (positive? i) (< cell (u32vector-ref out (sub1 i))))
        (refuse s "decreases, but the rows of a query must be together and the ids ascend"
                "row" i "element" cell "previous" (u32vector-ref out (sub1 i)))]
       [else (u32vector-set! out i cell)]))
   cells)
  out)

(define (series->single s series)
  (define cells (numeric-series->f64vector s series))
  (define out (make-f32vector (f64vector-length cells)))
  (for-each-cell (lambda (i x) (f32vector-set! out i x)) cells)
  out)

(define (series->f32vector series)
  (series->single (subject 'series->f32vector "the series" '()) series))

(define (dataframe-column->f32vector df column)
  (define name (if (string? column) column (list-ref (column-names df) column)))
  (series->single (subject 'dataframe-column->f32vector "the column" (list "column" name))
                  (ref df name)))
