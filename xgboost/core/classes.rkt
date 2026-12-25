#lang racket/base

;; The labels of a classifier: their classes, in order, and the code of each, by which
;; XGBoost knows it. The labels of one classifier are of one kind.

(require (only-in ffi/vector list->f32vector)
         (only-in polars series->vector series?)
         (only-in racket/format ~a ~s)
         (only-in racket/list first remove-duplicates)
         (only-in racket/match match)
         (only-in racket/symbol symbol->immutable-string)
         (only-in "input.rkt" cells->list column-cells column-name? missing? refuse))

(provide classes-kind
         classes-problem
         classes?
         label-cells
         label?
         labels->classes
         labels->codes
         labels-problem)

(define (label-kind label)
  (cond
    [(exact-integer? label) 'integer]
    [(string? label) 'string]
    [(symbol? label) 'symbol]
    [else #f]))

(define (label? v)
  (and (label-kind v) #t))

(define (classes-kind classes)
  (label-kind (first classes)))

;; The labels as a list. Those of a series of text are strings, also where Polars has symbols.
(define (label-cells y X)
  (define cells (if (column-name? y) (column-cells X y) y))
  (if (series? cells)
      (for/list ([cell (in-vector (series->vector cells))])
        (if (symbol? cell) (symbol->immutable-string cell) cell))
      (cells->list cells)))

(define (kind->string kind)
  (if (eq? kind 'integer) "an integer" (~a "a " kind)))

(define (labels-problem labels)
  (define (label-problem label i)
    (define kind (label-kind label))
    (cond
      [(missing? label) (~a "label " i " is missing")]
      [(not kind)
       (~a "label " i " is " (~s label) "; a label is an exact integer, a string or a symbol")]
      [(eq? kind (classes-kind labels)) #f]
      [else
       (~a "label 0 is " (kind->string (classes-kind labels))
           " and label " i " is " (kind->string kind))]))
  (for/or ([label (in-list labels)] [i (in-naturals)])
    (label-problem label i)))

(define (classes-problem classes)
  (match classes
    ['() "there are no labels; a classifier needs at least two classes"]
    [(list class) (~a "every label is " (~s class) "; a classifier needs at least two classes")]
    [_ #f]))

;; labels: without a problem.
(define (labels->classes labels)
  (define distinct
    (for/list ([label (in-list (remove-duplicates labels))])
      (if (string? label) (string->immutable-string label) label)))
  (match distinct
    ['() '()]
    [(cons (? exact-integer?) _) (sort distinct <)]
    [(cons (? string?) _) (sort distinct string<?)]
    [_ (sort distinct symbol<?)]))

;; Whether `v` is what `labels->classes` gives for some labels.
(define (classes? v)
  (and (list? v)
       (not (labels-problem v))
       (not (classes-problem v))
       (equal? v (labels->classes v))))

(define (labels->codes s labels classes)
  (define codes
    (for/hash ([class (in-list classes)] [code (in-naturals)])
      (values class (exact->inexact code))))
  (define (unknown row label)
    (refuse s "has a label that the training data does not have"
            "row" row
            "label" label
            "classes" classes))
  (list->f32vector
   (for/list ([label (in-list labels)] [row (in-naturals)])
     (hash-ref codes label (lambda () (unknown row label))))))
