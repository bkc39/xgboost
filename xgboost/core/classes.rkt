#lang racket/base

;; The labels of one classifier are of one kind.

(require (only-in ffi/vector list->f32vector)
         (only-in polars series->vector series?)
         (only-in racket/format ~a ~s)
         (only-in racket/list append* append-map first range remove-duplicates)
         (only-in racket/match match)
         (only-in threading ~> ~>>)
         (only-in "input.rkt"
                  ->category
                  cells->list
                  column-cells
                  column-name?
                  first-row
                  missing?
                  refuse
                  row-length)
         (only-in "row-values.rkt" label-columns label-source))

(provide classes-kind
         classes-problem
         classes?
         evaluation-text?
         label-cells
         label-places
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

(define (label-places y X #:text? [text? #t])
  (define places
    (match (label-source y X #:text? text?)
      [(cons names _) names]
      ['rows (~> y first-row row-length range)]
      ['cells '()]))
  (match places
    [(or '() (list _)) #f]
    [_ places]))

;; Whether a list of text is the labels of an evaluation set. It names columns if the training
;; labels were a list of names, or are several for each row.
(define (evaluation-text? y X)
  (not (or (label-places y X) (and (list? y) (label-columns y X #:text? #t)))))

(define (label-cells y X #:text? [text? #t])
  (define (column->list cells)
    (if (series? cells)
        (~>> cells series->vector vector->list (map ->category))
        (cells->list cells)))
  (match (label-source y X #:text? text?)
    [(cons names table)
     (~>> names
          (map (lambda (name) (column->list (column-cells table name))))
          (apply map list)
          append*)]
    ['rows (append-map cells->list (cells->list y))]
    ['cells (column->list y)]))

(define (kind->string kind)
  (if (eq? kind 'integer) "an integer" (~a "a " kind)))

(define (row-and-place i places)
  (define-values (row place) (quotient/remainder i (length places)))
  (values row (list-ref places place)))

(define (labels-problem labels [places #f])
  (define (label-name i)
    (cond
      [places
       (define-values (row place) (row-and-place i places))
       (~a "label " (~s place) " of row " row)]
      [else (~a "label " i)]))
  (define (label-problem label i)
    (define kind (label-kind label))
    (cond
      [(missing? label) (~a (label-name i) " is missing")]
      [(not kind)
       (~a (label-name i) " is " (~s label)
           "; a label is an exact integer, a string or a symbol")]
      [(eq? kind (classes-kind labels)) #f]
      [else
       (~a (label-name 0) " is " (kind->string (classes-kind labels))
           " and " (label-name i) " is " (kind->string kind))]))
  (for/or ([label (in-list labels)] [i (in-naturals)])
    (label-problem label i)))

(define (classes-problem classes [places #f])
  (match classes
    ['() "there are no labels; a classifier needs at least two classes"]
    [(list class) (~a "every label is " (~s class) "; a classifier needs at least two classes")]
    [(list _ _ _ ..1) ;; noqa
     #:when places
     (~a "y has " (length classes) " classes, " (~s classes #:max-width 80 #:limit-marker " ...)")
         "; with several labels for each row there must be two")]
    [_ #f]))

(define (labels->classes labels)
  (define distinct (remove-duplicates labels))
  (match distinct
    [(cons (? exact-integer?) _) (sort distinct <)]
    [(cons (? string?) _) (sort (map string->immutable-string distinct) string<?)]
    [_ (sort distinct symbol<?)]))

;; Whether `v` is what `labels->classes` gives for some labels.
(define (classes? v)
  (and (list? v)
       (not (labels-problem v))
       (not (classes-problem v))
       (equal? v (labels->classes v))))

(define (labels->codes s labels classes #:places [places #f])
  (define codes
    (for/hash ([class (in-list classes)] [code (in-naturals)])
      (values class (exact->inexact code))))
  (define (unknown i label)
    (define place
      (cond
        [places
         (define-values (row column) (row-and-place i places))
         (list "row" row "column" column)]
        [else (list "row" i)]))
    (apply refuse s "has a label that the training data does not have"
           `(,@place "label" ,label "classes" ,classes)))
  (list->f32vector
   (for/list ([label (in-list labels)] [i (in-naturals)])
     (hash-ref codes label (lambda () (unknown i label))))))
