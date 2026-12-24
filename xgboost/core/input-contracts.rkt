#lang racket/base

;; The contracts of the high-level API's input. Each refuses with a sentence
;; that says what is wrong with the argument.

(require ffi/vector
         (only-in racket/contract/base flat-contract-with-explanation the-unsupplied-arg)
         (only-in racket/contract/combinator raise-blame-error)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a ~s)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match-lambda)
         (only-in "../foreign.rkt" dmatrix-rows dmatrix?)
         "input.rkt")

(provide base-margin/c
         columns/c
         data-or-dmatrix/c
         data-source
         data/c
         evals/c
         f32-columns/c
         feature-names/c
         feature-types/c
         feature-weights/c
         group/c
         indptr/c
         input-agrees
         matrix-agrees
         missing/c
         ncol/c
         params/c
         raw-only/c
         row-values/c
         source
         training-input-agrees
         weights/c)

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

;; ---------------------------------------------------------------------------
;; Matrices

(define not-data "expected rows, a table, a DataFrame, or a flat f32vector or flvector")

(define (rows-problem rows)
  (define width (row-length (if (list? rows) (car rows) (vector-ref rows 0))))
  (define (problem row i)
    (cond
      [(not (row? row)) (~a "row " i " is not a list, vector, f32vector or flvector")]
      [(= (row-length row) width) #f]
      [else (~a "row " i " has " (row-length row) " cells, row 0 has " width)]))
  (cond
    [(zero? width) "expected at least one column"]
    [(list? rows) (for/or ([row (in-list rows)] [i (in-naturals)]) (problem row i))]
    [else (for/or ([row (in-vector rows)] [i (in-naturals)]) (problem row i))]))

(define (data-problem X)
  (cond
    [(flat? X) #f]
    [(named-data? X) (and (null? (data-names X)) "expected at least one column")]
    [(not (or (list? X) (vector? X))) not-data]
    [(zero? (row-length X)) "expected at least one row"]
    [(not (row? (if (list? X) (car X) (vector-ref X 0)))) not-data]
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

;; What a matrix offers to its keywords: X itself, or #f for one without column
;; names; and its number of rows, or #f while a flat X lacks its #:ncol.
(struct source (X rows))

(define (data-source X ncol)
  (define width (given ncol))
  (cond
    [(dmatrix? X) (source #f (dmatrix-rows X))]
    [(and (flat? X) (not width)) (source #f #f)]
    [else (source (and (named-data? X) X) (data-rows X width))]))

(define (source-names src)
  (match (source-X src)
    [#f #f]
    [X (data-names X)]))

;; ---------------------------------------------------------------------------
;; What selects and describes the columns

;; A DMatrix was made with its data, so only a keyword's default goes with one.
(define (raw-only/c X contract)
  (if (dmatrix? X)
      (explained 'absent
                 (lambda (v)
                   (and v (not (eqv? v +nan.0)) "X is a DMatrix, which has its data already")))
      contract))

(define missing/c
  (explained 'real? (lambda (v) (and (not (real? v)) "expected a real number"))))

(define (ncol/c X)
  (explained 'ncol/c
             (lambda (ncol)
               (cond
                 [(not ncol) #f]
                 [(not (flat? X)) "X is not a flat vector, so its number of columns is known"]
                 [(not (exact-positive-integer? ncol)) "expected a positive integer"]
                 [(zero? (remainder (row-length X) ncol)) #f]
                 [else (~a (row-length X) " values do not make rows of " ncol)]))))

(define (column-problem names name)
  (cond
    [(not names) (~a (~s name) " is a column name, but X has no column names")]
    [(member (column-name->string name) names) #f]
    [else (~a "X has no column named " (~s name))]))

(define (columns/c X)
  (explained 'columns/c
             (match-lambda
               [#f #f]
               [_ #:when (not (named-data? X)) "X has no column names"]
               [(list (? column-name? columns) ..1) ;; noqa
                (define names (data-names X))
                (define repeated (check-duplicates (map column-name->string columns)))
                (if repeated
                    (~a "column " (~s repeated) " is there twice")
                    (for/or ([column (in-list columns)]) (column-problem names column)))]
               [_ "expected a non-empty list of column names"])))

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
                 [(and width (pair? v)) (list-count-problem v width)]
                 [else #f]))))

(define (list-count-problem v width)
  (count-problem (length v) width "feature columns"))

(define (feature-names/c [width #f])
  (feature-list/c 'feature-names/c width feature-name-problem #:distinct? #t))

(define (feature-types/c [width #f])
  (feature-list/c 'feature-types/c
                  width
                  (lambda (type)
                    (and (not (member type '("int" "float" "i" "q" "c")))
                         (~a (~s type) " is not \"int\", \"float\", \"i\", \"q\" or \"c\"")))
                  #:distinct? #f))

;; ---------------------------------------------------------------------------
;; Values per row and per group

(define feature-weights/c
  (explained 'feature-weights/c
             (lambda (v)
               (and v
                    (not (sequence? v))
                    "expected a list, vector, f32vector, flvector or Polars series"))))

(define (ids? v)
  (or (sequence? v) (u32vector? v)))

(define (row-values-problem src v #:valid? [valid? sequence?])
  (cond
    [(not v) #f]
    [(column-name? v) (column-problem (source-names src) v)]
    [(valid? v) (count-problem (sequence-length v) (source-rows src) "rows")]
    [else
     (string-append "expected a sequence with one entry per row"
                    (if (source-X src) ", or a column name" ""))]))

(define (row-values/c src #:ids? [accept-ids? #f])
  (explained 'row-values/c
             (lambda (v) (row-values-problem src v #:valid? (if accept-ids? ids? sequence?)))))

(define (base-margin/c src)
  (explained 'base-margin/c
             (lambda (v)
               (define rows (source-rows src))
               (define n (and (sequence? v) (sequence-length v)))
               (if (and rows n (positive? rows) (positive? n) (zero? (remainder n rows)))
                   #f
                   (row-values-problem src v)))))

(define (group/c src)
  (explained
   'group/c
   (lambda (v)
     (define cells (and (ids? v) (integer-cells v #f)))
     (define sizes (and cells (cells->list cells)))
     (cond
       [(not v) #f]
       [(not (and sizes (andmap exact-nonnegative-integer? sizes)))
        "expected a sequence of group sizes, which are non-negative integers"]
       [(memv (source-rows src) (list #f (apply + sizes))) #f]
       [else (~a "the group sizes sum to " (apply + sizes) ", but there are "
                 (source-rows src) " rows")]))))

(define (cells->list cells)
  (define reversed '())
  (for-each-cell (lambda (_i cell) (set! reversed (cons cell reversed))) cells)
  (reverse reversed))

;; The number of queries, or #f where the ids are refused when they are read.
(define (count-queries src qid)
  (define cells (integer-cells qid (source-X src)))
  (define ids (and cells (cells->list cells)))
  (and ids
       (andmap exact-integer? ids)
       (or (null? ids) (apply <= ids))
       (for/fold ([queries 0] [previous #f] #:result queries) ([id (in-list ids)])
         (values (if (eqv? id previous) queries (add1 queries)) id))))

;; groups: the number of groups, 'unknown, or #f for a matrix without them.
(define (weights-problem src groups v)
  (cond
    [(or (not v) (not groups)) (row-values-problem src v)]
    [(column-name? v) "a column has a weight per row; ranking data has one per group"]
    [(not (sequence? v)) "expected a sequence with one weight per group"]
    [(eq? groups 'unknown) #f]
    [else (count-problem (sequence-length v) groups "groups")]))

(define (weights/c src #:group [group #f] #:qid [qid #f] #:groups [groups #f])
  (define n
    (cond
      [(given group) => sequence-length]
      [(given qid) => (lambda (ids) (or (count-queries src ids) 'unknown))]
      [else groups]))
  (explained 'weights/c (lambda (v) (weights-problem src n v))))

;; ---------------------------------------------------------------------------
;; Preconditions: #t, or a sentence about several arguments

(define (matrix-problem width group qid names types feature-weights)
  (define (count-of keyword v)
    (define problem
      (and (given v) (count-problem (sequence-length v) width "feature columns")))
    (and problem (~a keyword ": " problem)))
  (cond
    [(and (given group) (given qid)) "#:group and #:qid describe the same thing; give one"]
    [else
     (or (count-of "#:feature-names" names)
         (count-of "#:feature-types" types)
         (count-of "#:feature-weights" feature-weights))]))

(define (agrees problem)
  (or (not problem) problem))

(define (matrix-agrees width
                       #:group group
                       #:qid qid
                       #:feature-names names
                       #:feature-types types
                       #:feature-weights feature-weights)
  (agrees (matrix-problem width group qid names types feature-weights)))

;; named: the arguments that may name a column, by keyword.
(define (input-agrees X
                      ncol
                      columns
                      #:named [named '()]
                      #:group [group #f]
                      #:qid [qid #f]
                      #:feature-names [names #f]
                      #:feature-types [types #f]
                      #:feature-weights [feature-weights #f])
  (define used
    (for/list ([(keyword v) (in-dict named)]
               #:when (column-name? v))
      (cons (column-name->string v) keyword)))
  (define selected (or (given columns) '()))
  (define (width)
    (cond
      [(named-data? X) (length (feature-names X (given columns) (map car used)))]
      [(flat? X) (given ncol)]
      [else (row-length (if (list? X) (car X) (vector-ref X 0)))]))
  (agrees
   (cond
     [(dmatrix? X) #f]
     [(and (flat? X) (not (given ncol)))
      (~a "X is an " (if (f32vector? X) "f32vector" "flvector") ", which needs #:ncol")]
     [(for/or ([column (in-list selected)]) (assoc (column-name->string column) used))
      => (match-lambda
           [(cons name keyword) (~a "#:columns has " (~s name) ", the column of " keyword)])]
     [(zero? (width)) "X has no feature columns"]
     [else (matrix-problem (width) group qid names types feature-weights)])))

;; ---------------------------------------------------------------------------
;; Training

(define (evals/c X labels weights columns)
  (define used (filter column-name? (map given (list labels weights))))
  (define (named-set-problem set)
    (cond
      [(not (named-data? X)) "can be a table or a DataFrame only when X is one; make it a DMatrix"]
      [(not (column-name? (given labels)))
       "needs #:labels to name a column; or make it a DMatrix, with its labels"]
      [(sequence? (given weights))
       "needs #:weights to name a column; or make it a DMatrix, with its weights"]
      [else
       (define names (data-names set))
       (for/first ([column (in-list (append used (or (given columns) '())))]
                   #:unless (member (column-name->string column) names))
         (~a "has no column named " (~s column)))]))
  (define (set-problem name set)
    (define problem
      (cond
        [(dmatrix? set) #f]
        [(named-data? set) (named-set-problem set)]
        [else "has nowhere to carry labels; make it a DMatrix"]))
    (and problem (~a "evaluation set " (~s name) " " problem)))
  (explained 'evals/c
             (match-lambda
               [(list (cons (? string? names) sets) ...) (ormap set-problem names sets)] ;; noqa
               [_ "expected a list of pairs of a name and an evaluation set"])))

(define (training-input-agrees X ncol columns labels weights objective-fn)
  (if (or (dmatrix? X) (given labels) (given objective-fn))
      (input-agrees X ncol columns #:named `(("#:labels" . ,labels) ("#:weights" . ,weights)))
      "#:labels is missing: raw data needs it, or an #:objective-fn"))

(define (param-problem entry)
  (match entry
    [(cons (or (? string?) (? symbol?) (? keyword?))
           (or (? string?) (? symbol?) (? keyword?) (? real?) (? boolean?)))
     #f]
    [(list key value) (~a (~s entry) " is a list; write " (~s (cons key value)))]
    [_ (~a (~s entry) " is not a name paired with a string, symbol, number or boolean")]))

(define params/c
  (explained 'params/c
             (match-lambda
               [#f #f]
               [(? hash? params) (ormap param-problem (hash->list params))]
               [(? list? params) (ormap param-problem params)]
               [_ "expected a hash or an association list"])))
