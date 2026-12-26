#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     threading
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
         threading
         xgboost)

(provide by-class crew crew-chances fit)

(define titanic (load-dataset-table 'titanic))

(define (select table rows)
  (dataset-table (dataset-table-names table)
                 (for/list ([column (in-vector (dataset-table-columns table))])
                   (map (lambda (row) (vector-ref column row)) rows))))

(define passengers
  (~> (dataset-table-column titanic "class")
      vector->list
      (indexes-where (lambda (class) (not (equal? class "Crew"))))
      (select titanic _)))]

Without @racket[#:categorical], text is an error. The weight of a row is the number of its
people:

@chunk[<*>
(define fit
  (xgb-classifier-fit passengers "survived"
                      #:categorical #t
                      #:sample-weight "frequency"
                      #:n-estimators 50
                      #:max-depth 3))]

By the model, a woman of each class was more likely to survive than a man:

@chunk[<*>
(define (by-class sex)
  (define adults
    (dataset-table '("class" "sex" "age")
                   (list '("1st" "2nd" "3rd") (make-list 3 sex) (make-list 3 "Adult"))))
  (map second (xgb-classifier-predict-proba fit adults)))

(printf "women of each class: ~a\n" (by-class "Female"))
(printf "men of each class: ~a\n" (by-class "Male"))]

The model has not seen the class @racket["Crew"], and to predict with it is an error. With
@racket[#:unseen-category 'missing], such a value counts as missing, and takes the default
side of each split on the class:

@chunk[<*>
(define crew
  (dataset-table '("class" "sex" "age")
                 '(("Crew" "Crew") ("Female" "Male") ("Adult" "Adult"))))
(define crew-chances
  (map second (xgb-classifier-predict-proba fit crew #:unseen-category 'missing)))

(printf "women and men of the crew: ~a\n" crew-chances)]
