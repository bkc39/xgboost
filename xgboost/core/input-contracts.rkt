#lang racket/base

;; The contracts of the high-level API's input. Each refuses with a sentence
;; that says what is wrong with the argument.

(require ffi/vector
         (only-in racket/contract/base flat-contract-with-explanation the-unsupplied-arg)
         (only-in racket/contract/combinator raise-blame-error)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a ~s)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match-define match-lambda)
         (only-in "../foreign.rkt" dmatrix-cols dmatrix-rows dmatrix?)
         "input.rkt"
         (only-in "query-limits.rkt" matrix-labels-per-row)
         (only-in "row-values.rkt" label-columns label-source))

(provide agrees
         base-margin/c
         buffer-source
         column-arguments
         column-problem
         columns/c
         count-problem
         data-or-dmatrix/c
         data-problem
         data-source
         data/c
         dataframe-column/c
         entries/c
         explained
         dump-names/c
         f32-columns/c
         feature-count
         feature-names/c
         feature-types/c
         feature-weights/c
         flat-problem
         given
         ids?
         indptr/c
         input-agrees
         label-rows-problem
         labels-per-row
         labels/c
         margin-rows-problem
         missing/c
         ncol/c
         numbers/c
         raw-only/c
         row-values-problem
         row-values/c
         source-X
         source-features
         source-names
         source-rows)

;; problem: value -> #f, or a sentence.
(define (explained name problem)
  (flat-contract-with-explanation
   #:name name
   (lambda (v)
     (define sentence (problem v))
     (or (not sentence)
         (lambda (blame)
           (raise-blame-error blame v '("~a" given: "~e") sentence v))))))

(define (given v)
  (if (eq? v the-unsupplied-arg) #f v))

(define not-data "expected rows, a table, a DataFrame, or a flat f32vector or flvector")

(define (widths-problem rows width cells whose)
  (define (problem row i)
    (cond
      [(not (row? row)) (~a "row " i " is not a list, vector, f32vector or flvector")]
      [(= (row-length row) width) #f]
      [else (~a "row " i " has " (row-length row) " " cells ", " whose)]))
  (if (list? rows)
      (for/or ([row (in-list rows)] [i (in-naturals)]) (problem row i))
      (for/or ([row (in-vector rows)] [i (in-naturals)]) (problem row i))))

(define (rows-problem rows)
  (define width (row-length (first-row rows)))
  (if (zero? width)
      "expected at least one column"
      (widths-problem rows width "cells" (~a "row 0 has " width))))

(define (data-problem X)
  (cond
    [(flat? X) #f]
    [(named-data? X) (and (null? (data-names X)) "expected at least one column")]
    [(not (or (list? X) (vector? X))) not-data]
    [(zero? (row-length X)) "expected at least one row"]
    [(not (row? (first-row X))) not-data]
    [else (rows-problem X)]))

(define data/c (explained 'data/c data-problem))

(define data-or-dmatrix/c
  (explained '(or/c dmatrix? data/c) (lambda (X) (and (not (dmatrix? X)) (data-problem X)))))

(define f32-columns/c
  (explained 'f32-columns/c
             (match-lambda
               [(list (? f32vector? columns) ..1) ;; noqa
                (define n (f32vector-length (car columns)))
                (for/first ([column (in-list columns)]
                            [i (in-naturals)]
                            #:unless (= (f32vector-length column) n))
                  (~a "column " i " has " (f32vector-length column) " values, column 0 has " n))]
               [_ "expected a non-empty list of f32vectors"])))

(define indptr/c
  (explained 'indptr/c
             (lambda (indptr)
               (cond
                 [(not (u64vector? indptr)) "expected a u64vector"]
                 [(zero? (u64vector-length indptr)) "indptr is empty"]
                 [else #f]))))

;; The values of a CSR or CSC matrix, one for each index.
(define (entries/c indices)
  (define n-indices (u32vector-length indices))
  (explained 'entries/c
             (lambda (values)
               (cond
                 [(not (f32vector? values)) "expected an f32vector"]
                 [(= (f32vector-length values) n-indices) #f]
                 [else (~a "indices has length " n-indices
                           ", but values has length " (f32vector-length values))]))))

;; What the other arguments of a function must fit: X, or #f for a DMatrix or
;; buffers; the #:columns selected from it, or #f; and its numbers of rows and
;; columns. A flat X without its #:ncol has #f for both numbers.
(struct source (X selected rows width))

(define (buffer-source rows width)
  (source #f #f rows width))

(define (data-source X [ncol #f] [columns #f])
  (cond
    [(dmatrix? X) (buffer-source (dmatrix-rows X) (dmatrix-cols X))]
    [(not (flat? X))
     (define width (if (named-data? X) (length (data-names X)) (row-length (first-row X))))
     (source X (given columns) (data-rows X #f) width)]
    [(given ncol) => (lambda (width) (source X #f (data-rows X width) width))]
    [else (source X #f #f #f)]))

(define (source-names src)
  (define X (source-X src))
  (and X (data-names X)))

;; A DMatrix was made with its data, so only a keyword's default goes with one.
(define (raw-only/c X contract [default +nan.0])
  (if (dmatrix? X)
      (explained 'absent
                 (lambda (v)
                   (and v (not (eqv? v default)) "X is a DMatrix, which has its data already")))
      contract))

(define missing/c
  (explained 'real? (lambda (v) (and (not (real? v)) "expected a real number"))))

(define (flat-problem X ncol)
  (and (flat? X)
       (not (zero? (remainder (row-length X) ncol)))
       (~a (row-length X) " values do not make rows of " ncol)))

(define (ncol/c X)
  (explained 'ncol/c
             (lambda (ncol)
               (cond
                 [(not ncol) #f]
                 [(not (flat? X)) "X is not a flat vector, so its number of columns is known"]
                 [(not (exact-positive-integer? ncol)) "expected a positive integer"]
                 [else (flat-problem X ncol)]))))

(define (column-problem names name)
  (cond
    [(not names) (~a (~s name) " is a column name, but X has no column names")]
    [(member (column-name->string name) names) #f]
    [else (~a "X has no column named " (~s name))]))

;; names: a list of the columns of X that `columns` may name.
(define (column-list-problem names columns)
  (define repeated (check-duplicates (map column-name->string columns)))
  (if repeated
      (~a "column " (~s repeated) " is there twice")
      (for/or ([column (in-list columns)]) (column-problem names column))))

(define (columns/c X)
  (explained 'columns/c
             (match-lambda
               [#f #f]
               [_ #:when (not (named-data? X)) "X has no column names"]
               [(list (? column-name? columns) ..1) ;; noqa
                (column-list-problem (data-names X) columns)]
               [_ "expected a non-empty list of column names"])))

(define (dataframe-column/c df)
  (define names (data-names df))
  (explained 'dataframe-column/c
             (lambda (column)
               (cond
                 [(string? column)
                  (and (not (member column names)) (~a "df has no column named " (~s column)))]
                 [(not (exact-nonnegative-integer? column)) "expected a column's name or index"]
                 [(< column (length names)) #f]
                 [else (~a "df has " (length names) " columns, counted from 0")]))))

(define (count-problem n expected unit)
  (and expected (not (= n expected)) (~a n " values for " expected " " unit)))

(define (feature-name-problem name)
  (cond
    [(not (string? name)) "expected a list of strings"]
    [(name-problem name) => (lambda (problem) (~a (~s name) " " problem))]
    [else #f]))

;; With `width`, for a matrix that exists, where an empty list clears them;
;; without, for a keyword, which may be #f.
(define (feature-list/c name width element-problem #:distinct? distinct?)
  (explained name
             (lambda (v)
               (cond
                 [(not (or v width)) #f]
                 [(not (list? v)) "expected a list of strings"]
                 [(ormap element-problem v)]
                 [(and distinct? (check-duplicates v))
                  => (lambda (repeated) (~a "name " (~s repeated) " is there twice"))]
                 [(and width (pair? v)) (count-problem (length v) width "feature columns")]
                 [else #f]))))

(define (feature-names/c [width #f])
  (feature-list/c 'feature-names/c width feature-name-problem #:distinct? #t))

;; For the text of a dump, which any name but one with a NUL can be part of.
(define dump-names/c
  (explained 'dump-names/c
             (lambda (names)
               (cond
                 [(not names) #f]
                 [(not (and (list? names) (andmap string? names))) "expected a list of strings"]
                 [(findf (lambda (name) (regexp-match? #rx"\0" name)) names)
                  => (lambda (name) (~a (~s name) " has a NUL"))]
                 [else #f]))))

(define (feature-types/c [width #f])
  (feature-list/c 'feature-types/c
                  width
                  (lambda (type)
                    (and (not (member type '("int" "float" "i" "q" "c")))
                         (~a (~s type) " is not \"int\", \"float\", \"i\", \"q\" or \"c\"")))
                  #:distinct? #f))

(define (numbers-problem v)
  (and (not (numbers? v)) "expected a list, vector, f32vector, flvector or Polars series"))

(define numbers/c (explained 'numbers/c numbers-problem))

(define feature-weights/c
  (explained 'feature-weights/c (lambda (v) (and v (numbers-problem v)))))

(define (ids? v)
  (or (numbers? v) (u32vector? v)))

(define (row-values-problem src v #:valid? [valid? numbers?] #:optional? [optional? #t])
  (cond
    [(and optional? (not v)) #f]
    [(column-name? v) (column-problem (source-names src) v)]
    [(and (valid? v) (not (rows? v))) (count-problem (numbers-length v) (source-rows src) "rows")]
    [else
     (string-append "expected a sequence with one entry per row"
                    (if (source-names src) ", or a column name" ""))]))

(define (row-values/c src #:ids? [accept-ids? #f] #:optional? [optional? #t])
  (explained 'row-values/c
             (lambda (v)
               (row-values-problem src v
                                   #:valid? (if accept-ids? ids? numbers?)
                                   #:optional? optional?))))

(define (row-count-problem n rows cells)
  (and rows (not (= n rows)) (~a n " rows of " cells " for " rows " rows")))

(define (margin-rows-problem v n width whose #:cells [cells "values"])
  (cond
    [(row-count-problem (row-length v) n cells)]
    [(zero? width) (~a "row 0 has no " cells)]
    [else (widths-problem v width cells whose)]))

(define (equal-rows-problem v n cells)
  (define width (row-length (first-row v)))
  (margin-rows-problem v n width (~a "row 0 has " width) #:cells cells))

;; text?: strings and symbols are labels too, as for a classifier.
(define (label-rows-problem src v #:optional? [optional? #t] #:text? [text? #f])
  (define rows (source-rows src))
  (define (columns-problem columns)
    (define names (source-names src))
    (if (and text? (list? v) (not (ormap (lambda (column) (member column names)) columns)))
        (~a (count-problem (length v) rows "rows") ", and none is a column of X")
        (column-list-problem names columns)))
  (cond
    [(label-columns v (source-X src) #:text? text?) => columns-problem]
    [(named-data? v)
     (or (row-count-problem (data-rows v #f) rows "labels")
         (and (null? (data-names v)) "a table of labels needs at least one column"))]
    [(rows? v) (equal-rows-problem v rows "labels")]
    [else (row-values-problem src v #:optional? optional?)]))

(define (labels/c src #:optional? [optional? #t])
  (explained 'labels/c (lambda (v) (label-rows-problem src v #:optional? optional?))))

;; How many labels each row of X has, or #f without them. `labels` fits `labels/c`, and is
;; #f for a DMatrix, which has its own.
(define (labels-per-row X labels #:text? [text? #f])
  (if (dmatrix? X)
      (matrix-labels-per-row X)
      (match (label-source labels X #:text? text?)
        [(cons names table) (and (positive? (data-rows table #f)) (length names))]
        ['rows (row-length (first-row labels))]
        ['cells (and labels (positive? (numbers-length labels)) 1)])))

(define (base-margin/c src #:optional? [optional? #t])
  (explained 'base-margin/c
             (lambda (v)
               (define rows (source-rows src))
               (define n (and (numbers? v) (numbers-length v)))
               (cond
                 [(and rows (rows? v)) (equal-rows-problem v rows "values")]
                 [(and rows n (positive? rows) (positive? n) (zero? (remainder n rows))) #f]
                 [else (row-values-problem src v #:optional? optional?)]))))

;; used: the names of the columns that are not features. -> a list, or #f without names.
(define (source-features src used)
  (and (source-names src)
       (feature-names (source-X src) (source-selected src) used)))

(define (feature-count src used)
  (define features (source-features src used))
  (if features (length features) (source-width src)))

;; Preconditions: #t, or a sentence about several arguments. The arguments that
;; may name a column, and those with an entry per feature, are by keyword.
(define (agrees problem)
  (or (not problem) problem))

;; named: the arguments that may name columns, by keyword. -> the keyword by column.
(define (column-arguments named)
  (for*/list ([(keyword v) (in-dict named)]
              [name (in-list (if (member keyword '("#:labels" "y"))
                                 (named-label-columns v)
                                 (named-column v)))])
    (cons name keyword)))

(define (input-agrees src
                      #:named [named '()]
                      #:per-feature [per-feature '()]
                      #:group [group #f]
                      #:qid [qid #f])
  (match-define (source X selected _rows width) src)
  (define used (column-arguments named))
  (define features (feature-count src (map car used)))
  (define (selected-and-used)
    (for/or ([column (in-list (or selected '()))])
      (assoc (column-name->string column) used)))
  (agrees
   (cond
     [(not width)
      (~a "X is an " (if (f32vector? X) "f32vector" "flvector") ", which needs #:ncol")]
     [(selected-and-used)
      => (match-lambda
           [(cons name keyword) (~a "#:columns has " (~s name) ", the column of " keyword)])]
     [(and X (zero? features)) "X has no feature columns"]
     [(and (given group) (given qid)) "#:group and #:qid describe the same thing; give one"]
     [else
      (for/or ([(keyword v) (in-dict per-feature)]
               #:when (given v))
        (define problem (count-problem (numbers-length v) features "feature columns"))
        (and problem (~a keyword ": " problem)))])))
