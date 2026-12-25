#lang racket/base

;; Tables given as '(("color" "red" ...) ("size" 1.0 ...)), in which NaN is missing,
;; and a small categorical problem.

(require (only-in datasets/core dataset-missing dataset-table)
         (only-in racket/dict dict-keys dict-values)
         (only-in racket/list index-of)
         "../main.rkt")

(provide colors
         columns->codes
         columns->table
         fit
         select-rows
         sizes
         toy
         toy-labels)

(define (nan->missing cell)
  (if (eqv? cell +nan.0) dataset-missing cell))

(define (columns->table columns)
  (dataset-table (dict-keys columns)
                 (for/list ([cells (in-list (dict-values columns))])
                   (map nan->missing cells))))

(define (select-rows columns indexes)
  (for/list ([column (in-list columns)])
    (cons (car column)
          (for/list ([i (in-list indexes)]) (list-ref (cdr column) i)))))

;; Rows of numbers, with the code of each value of a column that `categories` has.
(define (columns->codes columns categories)
  (apply map list
         (for/list ([column (in-list columns)])
           (define own (assoc (car column) categories))
           (for/list ([cell (in-list (cdr column))])
             (if (and own (not (eqv? cell +nan.0))) (index-of (cdr own) cell) cell)))))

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
