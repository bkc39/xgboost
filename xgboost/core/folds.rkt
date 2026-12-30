#lang racket/base

;; The folds of cross-validation: drawing them, checking those that are given, and
;; taking their rows. Ranking data is divided by query, and a query stays whole.

(require ffi/vector
         (only-in racket/format ~a ~s)
         (only-in racket/list argmax check-duplicates group-by list-prefix? range split-at)
         (only-in racket/match match match-define match-lambda)
         (only-in threading ~>)
         (prefix-in foreign: (except-in "../foreign.rkt" dmatrix-slice))
         (prefix-in foreign: (only-in "../foreign/dmatrix/ops.rkt" dmatrix-slice))
         (only-in "input-contracts.rkt" data-source explained given source-rows)
         (only-in "query-limits.rkt" matrix-labels-per-row))

(provide (struct-out fold)
         default-folds
         folds-agree
         folds/c
         folds->tests
         make-folds
         take-part)

;; rows: a list or vector. queries: a list of the queries that they are, in the same
;; order, or #f for data without them.
(struct part (rows queries))
(struct fold (train test))

;; Where each query begins, and the end of the last; or #f.
(define (query-bounds dm)
  (define bounds (foreign:dmatrix-get-uint-info dm "group_ptr"))
  (and (> (u32vector-length bounds) 1) bounds))

(define (query-count bounds)
  (sub1 (u32vector-length bounds)))

(define (query-size bounds query)
  (- (u32vector-ref bounds (add1 query)) (u32vector-ref bounds query)))

(define (query-rows bounds query)
  (range (u32vector-ref bounds query) (u32vector-ref bounds (add1 query))))

(define (row-numbers? v)
  (or (list? v) (vector? v)))

(define (rows->list rows)
  (if (vector? rows) (vector->list rows) rows))

(define (side-problem rows n purpose)
  (define (row? v)
    (and (exact-nonnegative-integer? v) (or (not n) (< v n))))
  (define all (rows->list rows))
  (define wrong (memf (lambda (v) (not (row? v))) all))
  (cond
    [(null? all) (~a "has no rows to " purpose)]
    [wrong
     (~a "has " (~s (car wrong)) " among those to " purpose ", which is not a row from 0"
         (if n (~a " to " (sub1 n)) ""))]
    [else #f]))

(define (fold-problem v n)
  (match v
    [(cons (? row-numbers? train) (? row-numbers? test))
     (or (side-problem train n "train on") (side-problem test n "test"))]
    [(? row-numbers? test)
     (define repeated (check-duplicates (rows->list test)))
     (cond
       [(side-problem test n "test")]
       [repeated (~a "has row " repeated " twice")]
       [(eqv? (length (rows->list test)) n) "tests every row, which leaves none to train on"]
       [else #f])]
    [_ "is not a list or vector of the rows to test, or a pair of those to train on and to test"]))

(define (number-problem k X ncol)
  (define bounds (and (foreign:dmatrix? X) (query-bounds X)))
  (define-values (limit unit)
    (if bounds
        (values (query-count bounds) "queries")
        (values (source-rows (data-source X ncol)) "rows")))
  (and limit
       (not (<= 2 k limit))
       (~a k " folds for " limit " " unit "; expected from 2 folds to one for each")))

(define (folds/c X ncol)
  (define n (source-rows (data-source X ncol)))
  (explained 'folds/c
             (match-lambda
               [(? exact-nonnegative-integer? k) (number-problem k X ncol)]
               [(? list? (? pair? folds))
                (for/or ([v (in-list folds)]
                         [i (in-naturals)])
                  (define problem (fold-problem v n))
                  (and problem (~a "fold " i " " problem)))]
               [_ "expected a number of folds, or a list with the rows of each"])))

(define default-folds 3)

;; A precondition: #t, or a sentence. The contract of an argument is not that of its
;; default.
(define (folds-agree X ncol folds stratified?)
  (define default-problem
    (and (not (given folds)) (number-problem default-folds X ncol)))
  (cond
    [default-problem (string-append "#:folds is missing: " default-problem)]
    [(not (given stratified?)) #t]
    [(pair? folds) "#:stratified? is for drawing folds, but #:folds has them"]
    [(and (foreign:dmatrix? X) (query-bounds X))
     "#:stratified? is for the classes of rows, but X is ranking data, divided by query"]
    [else #t]))

;; Fisher and Yates' shuffle, whose draws are part of what `cv` promises.
(define (shuffle! items generator)
  (for ([i (in-range (sub1 (vector-length items)) 0 -1)])
    (define j (random (add1 i) generator))
    (define item (vector-ref items i))
    (vector-set! items i (vector-ref items j))
    (vector-set! items j item)))

;; Divides 0 to n - 1 into k sorted lists, whose lengths differ by one at most and do
;; not increase. Without a generator they stay in order.
(define (divide n k generator)
  (define all (build-vector n values))
  (when generator
    (shuffle! all generator))
  (for/fold ([parts '()]
             [left (vector->list all)]
             #:result (reverse parts))
            ([i (in-range k)])
    (define-values (units later) (split-at left (quotient (+ (length left) (- k i 1)) (- k i))))
    (values (cons (sort units <) parts) later)))

(define (class-rows dm k)
  (define labels (foreign:dmatrix-get-float-info dm "label"))
  (define n (foreign:dmatrix-rows dm))
  (define labels-per-row (matrix-labels-per-row dm))
  (when (and labels-per-row (> labels-per-row 1))
    (raise-arguments-error 'cv
                           "#:stratified? needs one label for each row"
                           "labels for each row" labels-per-row
                           "rows" n))
  (unless (= (f32vector-length labels) n)
    (raise-arguments-error 'cv
                           "#:stratified? needs a label for each row"
                           "labels" (f32vector-length labels)
                           "rows" n))
  (for ([label (in-list (f32vector->list labels))]
        [row (in-naturals)])
    (unless (and (integer? label) (>= label 0.0))
      (raise-arguments-error 'cv
                             "#:stratified? needs labels that are the numbers of classes, from 0"
                             "label" label
                             "row" row)))
  (define (class-of row)
    (inexact->exact (f32vector-ref labels row)))
  (define classes (group-by class-of (range n)))
  (define largest (argmax length (sort classes < #:key (compose1 class-of car))))
  (when (< (length largest) k)
    (raise-arguments-error 'cv
                           "#:stratified? needs a class with a row for every fold"
                           "folds" k
                           "largest class" (class-of (car largest))
                           "its rows" (length largest)))
  classes)

;; scikit-learn's rule: with the rows sorted by class, the i-th counts for fold i mod k.
;; So many rows of each class go to each fold, which is drawn, or in order.
(define (divide-classes dm k generator)
  (define fold-of (make-vector (foreign:dmatrix-rows dm)))
  (for/fold ([start 0]) ([rows (in-list (class-rows dm k))])
    (define end (+ start (length rows)))
    (define folds
      (~> (for/list ([i (in-range start end)]) (remainder i k)) (sort <) list->vector))
    (when generator
      (shuffle! folds generator))
    (for ([row (in-list rows)]
          [i (in-vector folds)])
      (vector-set! fold-of row i))
    end)
  (define tests (make-vector k '()))
  (for ([row (in-range (sub1 (vector-length fold-of)) -1 -1)])
    (define i (vector-ref fold-of row))
    (vector-set! tests i (cons row (vector-ref tests i))))
  (vector->list tests))

(define (complement n units)
  (define left (make-vector n #t))
  (for ([unit (in-list units)])
    (vector-set! left unit #f))
  (for/list ([unit (in-range n)] #:when (vector-ref left unit))
    unit))

(define (draw-folds dm k stratified? generator)
  (define bounds (query-bounds dm))
  (define (queries->part queries)
    (part (for*/list ([query (in-list queries)] [row (in-list (query-rows bounds query))])
            row)
          queries))
  (define (rows->part rows)
    (part rows #f))
  (define-values (n ->part)
    (if bounds
        (values (query-count bounds) queries->part)
        (values (foreign:dmatrix-rows dm) rows->part)))
  (define tests
    (if stratified?
        (divide-classes dm k generator)
        (divide n k generator)))
  (for/list ([test (in-list tests)]
             [i (in-naturals)])
    (define drawn (fold (->part (complement n test)) (->part test)))
    (for ([side (in-list (list (fold-train drawn) (fold-test drawn)))]
          #:when (null? (part-rows side)))
      (raise-arguments-error 'cv
                             "a fold drawn from the queries has no rows, as some queries have none"
                             "fold" i
                             "queries" (part-queries side)))
    drawn))

(define (rows->queries rows bounds fold-index)
  (define query-of
    (for*/vector #:length (u32vector-ref bounds (query-count bounds))
                 ([query (in-range (query-count bounds))]
                  [_ (in-range (query-size bounds query))])
      query))
  (let loop ([left (rows->list rows)] [queries '()])
    (match left
      ['() (reverse queries)]
      [(cons row _)
       (define query (vector-ref query-of row))
       (define whole (query-rows bounds query))
       (unless (list-prefix? whole left)
         (raise-arguments-error 'cv
                                "#:folds has a fold that splits a query, or reorders its rows"
                                "fold" fold-index
                                "query" query
                                "rows of the query" whole))
       (loop (list-tail left (length whole)) (cons query queries))])))

(define (read-folds dm folds)
  (define bounds (query-bounds dm))
  (define n (foreign:dmatrix-rows dm))
  (for/list ([v (in-list folds)]
             [i (in-naturals)])
    (define (->part rows)
      (part rows (and bounds (rows->queries rows bounds i))))
    (match v
      [(cons (? row-numbers? train) test) (fold (->part train) (->part test))]
      [test
       (define test-part (->part test))
       (fold (->part (complement n (rows->list test))) test-part)])))

(define (make-folds dm folds #:stratified? stratified? #:shuffle? shuffle? #:random-state seed)
  (define (generator)
    (define own (make-pseudo-random-generator))
    (parameterize ([current-pseudo-random-generator own])
      (random-seed seed))
    own)
  (if (list? folds)
      (read-folds dm folds)
      (draw-folds dm folds stratified? (and shuffle? (generator)))))

(define (folds->tests folds)
  (for/list ([f (in-list folds)])
    (part-rows (fold-test f))))

(define (query-weights dm bounds)
  (define weights (foreign:dmatrix-get-float-info dm "weight"))
  (define n (f32vector-length weights))
  (unless (memv n (list 0 (query-count bounds)))
    (raise-arguments-error 'cv
                           "X is ranking data, whose weights are not one for each query"
                           "weights" n
                           "queries" (query-count bounds)))
  (and (positive? n) weights))

;; XGBoost's slice has neither the queries nor their weights.
(define (take-part dm p)
  (match-define (part rows queries) p)
  (define bounds (and queries (query-bounds dm)))
  (define weights (and queries (query-weights dm bounds)))
  (define slice (foreign:dmatrix-slice dm rows #:allow-groups? #t #:who 'cv))
  (when queries
    (define sizes (map (lambda (query) (query-size bounds query)) queries))
    (foreign:dmatrix-set-uint-info! slice "group" (list->u32vector sizes)))
  (when weights
    (define own (map (lambda (query) (f32vector-ref weights query)) queries))
    (foreign:dmatrix-set-float-info! slice "weight" (list->f32vector own)))
  slice)
