#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag "ex-categorical"]{Categories and counted rows}

@margin-note{Source: @filepath{xgboost/examples/33-categorical.rkt}}

A split can divide the categories of a column of text. The table @racket['titanic] counts the
people on the ship by @tt{class}, @tt{sex}, @tt{age} and whether they @tt{survived}, and each
of its 32 rows stands for @tt{frequency} people (R Core Team, from the R package
@tt{datasets}, under GPL-2 or GPL-3). The model learns from the passengers. For the crew,
@tt{class} is @racket["Crew"]:

@chunk[<*>
(require datasets/core
         racket/list
         xgboost)

(provide by-class crew crew-chances fit)

(define titanic (load-dataset-table 'titanic))

(define (select rows)
  (dataset-table (dataset-table-names titanic)
                 (for/list ([column (in-vector (dataset-table-columns titanic))])
                   (map (lambda (row) (vector-ref column row)) rows))))

(define-values (crew-rows passenger-rows)
  (partition (lambda (row)
               (equal? (vector-ref (dataset-table-column titanic "class") row) "Crew"))
             (range (dataset-table-row-count titanic))))
(define crew (select crew-rows))]

Without @racket[#:categorical], text is an error. The weight of a row is the number of its
people:

@chunk[<*>
(define fit
  (xgb-classifier-fit (select passenger-rows) "survived"
                      #:categorical #t
                      #:sample-weight "frequency"
                      #:n-estimators 50
                      #:max-depth 3))

(booster-categories (xgb-classifier-result-booster fit))]

By the model, a woman of each class was more likely to survive than a man:

@chunk[<*>
(define (by-class sex)
  (define adults
    (dataset-table '("class" "sex" "age")
                   (list '("1st" "2nd" "3rd") (make-list 3 sex) (make-list 3 "Adult"))))
  (map second (xgb-classifier-predict-proba fit adults)))

(by-class "Female")
(by-class "Male")]

The model has not seen the class @racket["Crew"], and to predict with it is an error. With
@racket[#:unseen-category 'missing], such a value counts as missing, and the other columns
decide:

@chunk[<*>
(define crew-chances
  (map second (xgb-classifier-predict-proba fit crew #:unseen-category 'missing)))

(first crew-chances)]
