#lang racket/base

;; Tables given as '(("color" "red" ...) ("size" 1.0 ...)), in which NaN is missing,
;; and a small categorical problem.

(require (only-in datasets/core dataset-missing dataset-table)
         (only-in polars dataframe [dtype dtype-of] polars-null series series->list)
         (only-in racket/dict dict-keys dict-ref dict-values in-dict)
         (only-in racket/list index-of remove-duplicates)
         (only-in racket/match match-define)
         (only-in threading ~>)
         "../main.rkt")

(provide colors
         columns->dataframe
         columns->codes
         columns->table
         fit
         select-rows
         sizes
         toy
         toy-labels)

(define ((nan->missing [missing dataset-missing]) cell)
  (if (eqv? cell +nan.0) missing cell))

(define (columns->table columns)
  (dataset-table (dict-keys columns)
                 (for/list ([cells (in-list (dict-values columns))])
                   (map (nan->missing) cells))))

;; dtype: 'string, 'categorical or 'enum, for the columns of text. An enum has the
;; values in the order of their first appearance.
(define (columns->dataframe columns dtype)
  (define (enum-of cells)
    (cons 'enum (~> cells (filter string? _) remove-duplicates (map string->symbol _))))
  (dataframe (for/list ([(name cells) (in-dict columns)])
               (define s (series (map (nan->missing polars-null) cells) #:name name))
               (cond
                 [(eq? (dtype-of s) 'string)
                  (series (series->list s) #:name name
                          #:dtype (if (eq? dtype 'enum) (enum-of cells) dtype))]
                 [else s]))))

(define (select-rows columns indexes)
  (for/list ([column (in-list columns)])
    (match-define (cons name cells) column)
    (cons name
          (for/list ([i (in-list indexes)]) (list-ref cells i)))))

;; Rows of numbers, with the code of each value of a column that `categories` has.
(define (columns->codes columns categories)
  (apply map list
         (for/list ([column (in-list columns)])
           (match-define (cons name cells) column)
           (define own (dict-ref categories name #f))
           (for/list ([cell (in-list cells)])
             (if (and own (not (eqv? cell +nan.0))) (index-of own cell) cell)))))

(define colors '("red" "green" "blue" "red" +nan.0 "green" "blue" "red" "green" +nan.0 "red" "blue"))
(define sizes '(1.0 2.0 3.0 4.0 5.0 6.0 0.0 1.0 2.0 3.0 4.0 0.0))
(define toy `(("color" ,@colors) ("size" ,@sizes)))
(define toy-labels '(9.0 1.0 5.0 9.0 3.0 1.0 5.0 9.0 1.0 3.0 9.0 5.0))

(define (fit X
             #:labels [labels toy-labels]
             #:categorical [categorical #f]
             #:unseen-category [unseen-category 'error]
             #:params [params '()]
             #:rounds [rounds 3]
             #:evals [evals '()]
             #:from [from #f])
  (train X
         #:labels (if (dmatrix? X) #f labels)
         #:categorical categorical
         #:unseen-category unseen-category
         #:params (append params '((min_child_weight . 0) (lambda . 0) (verbosity . 0)))
         #:rounds rounds
         #:evals evals
         #:from from
         #:verbose-eval #f))
