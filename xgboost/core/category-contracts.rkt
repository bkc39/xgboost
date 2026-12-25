#lang racket/base

;; The contracts of #:categorical and #:unseen-category.

(require (only-in racket/contract/base cons/c listof or/c)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a ~s)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match-lambda)
         (only-in "categories.rkt" category-list? entry-name)
         (only-in "input-contracts.rkt" column-problem explained given)
         (only-in "input.rkt" column-name->string column-name? data-names named-data?))

(provide categorical-agrees
         categorical/c
         categories/c
         unseen-category/c)

(define categories/c
  (listof (cons/c string? (listof (or/c string? exact-integer?)))))

(define unseen-category/c (or/c 'error 'missing))

(define (categories-problem entry)
  (match entry
    [(cons _ categories)
     #:when (not (category-list? categories))
     (define repeated (check-duplicates categories))
     (~a "the categories of " (~s (entry-name entry))
         (if repeated
             (~a " have " (~s repeated) " twice")
             " are not a list of strings, or of integers"))]
    [_ #f]))

(define (categorical/c X columns)
  (define selected (map column-name->string (or (given columns) '())))
  (define (feature-problem name)
    (or (column-problem (data-names X) name)
        (and (pair? selected)
             (not (member name selected))
             (~a "#:columns does not have " (~s name)))))
  (explained 'categorical/c
             (match-lambda
               [(or #f '()) #f]
               [_ #:when (not (named-data? X))
                  (string-append "X is not a table or a DataFrame; give dmatrix codes, "
                                 "with \"c\" in #:feature-types")]
               [#t #f]
               [(list (and entries (or (? column-name?) (cons (? column-name?) (? list?)))) ...) ;; noqa
                (define names (map entry-name entries))
                (define repeated (check-duplicates names))
                (if repeated
                    (~a "column " (~s repeated) " is there twice")
                    (or (ormap feature-problem names) (ormap categories-problem entries)))]
               [_ (string-append "expected #t, or a list of column names and of pairs "
                                 "of a column name and its categories")])))

;; A precondition: #t, or a sentence. `named` has the arguments that may name a
;; column, by keyword.
(define (categorical-agrees categorical named [feature-types #f])
  (define used
    (for/list ([(keyword v) (in-dict named)]
               #:when (column-name? v))
      (cons (column-name->string v) keyword)))
  (match (given categorical)
    [(or #f '()) #t]
    [_ #:when (given feature-types)
       (string-append "#:categorical and #:feature-types both say which features are categorical; "
                      "give one")]
    [(? list? entries)
     (or (for/or ([entry (in-list entries)])
           (match (assoc (entry-name entry) used)
             [(cons name keyword) (~a "#:categorical has " (~s name) ", the column of " keyword)]
             [#f #f]))
         #t)]
    [_ #t]))
