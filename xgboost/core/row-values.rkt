#lang racket/base

(require ffi/vector
         (only-in polars column-names dtype ref series->vector series?)
         (only-in racket/flonum fl< flabs)
         (only-in racket/match match)
         (only-in racket/math nan?)
         (only-in racket/performance-hint define-inline)
         "input.rkt")

(provide dataframe-column->f32vector
         integer-cells
         label-columns
         label-source
         labels->f32vector
         margins->f32vector
         nested
         row-values->f32vector
         row-values->u32vector
         series->f32vector)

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

;; proc: ((at row column cell) -> any) -> any, which calls it for every cell, `at` row-major.
;; what: the field of an error that has the column.
(define (cells-by-row->f32vector s nrow ncol what visit-cells)
  (define out (make-f32vector (* nrow ncol)))
  (visit-cells
   (lambda (at row column cell)
     (define x (cell->flonum cell))
     (define problem (number-problem x 'finite))
     (when problem
       (refuse s problem "row" row what column "element" cell))
     (f32vector-set! out at x)))
  out)

(define (rows->f32vector s rows what)
  (define ncol (row-length (first-row rows)))
  (cells-by-row->f32vector s (row-length rows) ncol what
                           (lambda (write!) (for-each-cell-of-rows write! s rows ncol))))

;; Base margins: a number per row, all of them row by row, or rows of them.
(define (margins->f32vector s v X)
  (if (rows? v)
      (rows->f32vector s v "output")
      (row-values->f32vector s v X 'finite)))

;; The columns of X that labels name, or #f. text?: labels may be text too, so a list with
;; one for each row has the labels.
(define (label-columns v X #:text? [text? #f])
  (define names (if (named-data? X) (named-label-columns v) '()))
  (and (pair? names)
       (not (and text? (list? v) (= (length v) (data-rows X #f))))
       names))

;; (cons names table) of the columns that have the labels, 'rows, or 'cells for one per row.
(define (label-source v X #:text? [text? #f])
  (cond
    [(label-columns v X #:text? text?) => (lambda (names) (cons names X))]
    [(named-data? v) (cons (data-names v) v)]
    [(rows? v) 'rows]
    [else 'cells]))

(define (columns->f32vector s names X)
  (define ncol (length names))
  (define (visit-cells write!)
    (for ([name (in-list names)]
          [j (in-naturals)])
      (define cells (column-cells X name))
      (define type (if (series? cells) (dtype cells) 'real))
      (for-each-cell (lambda (i cell) (write! (+ (* i ncol) j) i name cell))
                     (numeric-cells s name cells type))))
  (cells-by-row->f32vector s (data-rows X #f) ncol "label" visit-cells))

(define (labels->f32vector s v X)
  (match (label-source v X)
    [(cons (list name) table) (row-values->f32vector s name table 'finite)]
    [(cons names table) (columns->f32vector s names table)]
    ['rows (rows->f32vector s v "label")]
    ['cells (row-values->f32vector s v X 'finite)]))

(define (nested vector shape [start 0])
  (match shape
    [(list n)
     (for/list ([i (in-range start (+ start n))])
       (f32vector-ref vector i))]
    [(cons n row-shape)
     (define size (apply * row-shape))
     (for/list ([i (in-range n)])
       (nested vector row-shape (+ start (* i size))))]))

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
