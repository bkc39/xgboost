#lang racket/base

;; The contracts of the high-level API's input. Each refuses with a sentence
;; that says what is wrong with the argument.

(require ffi/vector
         (only-in racket/contract/base
                  ->
                  ->i
                  cons/c
                  flat-contract-with-explanation
                  flat-named-contract
                  if/c
                  listof
                  non-empty-listof
                  or/c
                  rename-contract
                  the-unsupplied-arg)
         (only-in racket/contract/combinator raise-blame-error)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a ~s)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match-define match-lambda)
         (only-in "../foreign.rkt" booster? dmatrix-cols dmatrix-rows dmatrix?)
         (only-in "booster.rkt" params->pairs)
         "input.rkt")

(provide base-margin/c
         buffer-source
         checkpoint-name/c
         column-problem
         columns/c
         data-or-dmatrix/c
         data-problem
         data-source
         data/c
         dataframe-column/c
         entries/c
         eval-history/c
         eval-metric/c
         evals/c
         explained
         f32-columns/c
         feature-count
         feature-names/c
         feature-types/c
         feature-weights/c
         flat-problem
         given
         group/c
         hook/c
         indptr/c
         input-agrees
         margin-rows-problem
         metric-fn/c
         missing/c
         ncol/c
         needs-evals
         numbers/c
         params-problem
         params/c
         rates/c
         raw-only/c
         row-values-problem
         row-values/c
         source-X
         source-names
         source-rows
         trained/c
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
    [(valid? v) (count-problem (numbers-length v) (source-rows src) "rows")]
    [else
     (string-append "expected a sequence with one entry per row"
                    (if (source-names src) ", or a column name" ""))]))

(define (row-values/c src #:ids? [accept-ids? #f])
  (explained 'row-values/c
             (lambda (v) (row-values-problem src v #:valid? (if accept-ids? ids? numbers?)))))

(define (margin-rows-problem v n width whose)
  (cond
    [(not (= (row-length v) n)) (~a (row-length v) " rows of values for " n " rows")]
    [(zero? width) "row 0 has no values"]
    [else (widths-problem v width "values" whose)]))

(define (base-margin/c src)
  (explained 'base-margin/c
             (lambda (v)
               (define rows (source-rows src))
               (define n (and (numbers? v) (numbers-length v)))
               (cond
                 [(and rows (rows? v))
                  (define width (row-length (first-row v)))
                  (margin-rows-problem v rows width (~a "row 0 has " width))]
                 [(and rows n (positive? rows) (positive? n) (zero? (remainder n rows))) #f]
                 [else (row-values-problem src v)]))))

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
    [(not (numbers? v)) "expected a sequence with one weight per group"]
    [(eq? groups 'unknown) #f]
    [else (count-problem (numbers-length v) groups "groups")]))

(define (weights/c src #:group [group #f] #:qid [qid #f] #:groups [groups #f])
  (define n
    (cond
      [(given group) => numbers-length]
      [(given qid) => (lambda (ids) (or (count-queries src ids) 'unknown))]
      [else groups]))
  (explained 'weights/c (lambda (v) (weights-problem src n v))))

;; used: the names of the columns that are not features.
(define (feature-count src used)
  (match-define (source X selected _rows width) src)
  (if (source-names src)
      (length (feature-names X selected used))
      width))

;; Preconditions: #t, or a sentence about several arguments. The arguments that
;; may name a column, and those with an entry per feature, are by keyword.
(define (agrees problem)
  (or (not problem) problem))

(define (input-agrees src
                      #:named [named '()]
                      #:per-feature [per-feature '()]
                      #:group [group #f]
                      #:qid [qid #f])
  (match-define (source X selected _rows width) src)
  (define used
    (for/list ([(keyword v) (in-dict named)]
               #:when (column-name? v))
      (cons (column-name->string v) keyword)))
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

(define (training-input-agrees X ncol columns labels weights objective-fn)
  (if (or (dmatrix? X) (given labels) (given objective-fn))
      (input-agrees (data-source X ncol columns)
                    #:named `(("#:labels" . ,labels) ("#:weights" . ,weights)))
      "#:labels is missing: raw data needs it, or an #:objective-fn"))

(define (evals/c X labels weights columns)
  (define used (filter column-name? (map given (list labels weights))))
  (define (named-set-problem set)
    (cond
      [(not (named-data? X)) "can be a table or a DataFrame only when X is one; make it a DMatrix"]
      [(not (column-name? (given labels)))
       "needs #:labels to name a column; or make it a DMatrix, with its labels"]
      [(numbers? (given weights))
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
  (define (names-problem names)
    (cond
      [(findf (lambda (name) (regexp-match? #rx"[\t\n\0]" name)) names)
       => (lambda (name) (~a "name " (~s name) " has a tab, a newline or a NUL"))]
      [(check-duplicates names) => (lambda (name) (~a "name " (~s name) " is there twice"))]
      [else #f]))
  (explained 'evals/c
             (match-lambda
               [(list (cons (? string? names) sets) ...) ;; noqa
                (or (names-problem names) (ormap set-problem names sets))]
               [_ "expected a list of pairs of a name and an evaluation set"])))

(define (needs-evals keyword v evals [needed "an evaluation set in #:evals"])
  (agrees (and (given v)
               (null? (or (given evals) '()))
               (~a keyword " needs " needed))))

(define metric-name/c (or/c string? symbol?))
(define eval-metric/c (or/c #f metric-name/c (non-empty-listof metric-name/c)))
(define metric-score/c (cons/c string? real?))
(define metric-fn/c
  (-> f32vector? dmatrix? (or/c metric-score/c (non-empty-listof metric-score/c))))

;; In `cv` a hook gets the folds' boosters, and a score is a mean and a deviation.
(define trained/c (or/c booster? (non-empty-listof booster?)))
(define score/c (or/c flonum? (cons/c flonum? flonum?)))
(define round-scores/c (listof (cons/c string? (listof (cons/c string? score/c)))))

(define hook/c
  (-> trained/c exact-nonnegative-integer? round-scores/c (or/c boolean? void?)))

(define checkpoint-name/c
  (explained 'checkpoint-name/c
             (match-lambda
               [(? string? name)
                #:when (not (regexp-match? #rx"\0" name))
                (define-values (base _file _directory?) (split-path (string-append name "_0.ubj")))
                (and (path? base)
                     "the name of a checkpoint is not a path; it goes into the directory")]
               [_ "expected a string without a NUL"])))

;; XGBoost keeps a learning rate as a float32, whose largest is this.
(define largest-rate 3.4028234663852886e38)

(define (rate-problem rate round)
  (and (not (and (real? rate) (<= 0 rate largest-rate)))
       (~a "the rate of round " round ", " (~s rate) ", is not a finite number >= 0")))

(define (rate/c round)
  (explained 'rate/c (lambda (rate) (rate-problem rate round))))

(define (rates-problem rates)
  (if (list? rates)
      (for/or ([rate (in-list rates)]
               [round (in-naturals)])
        (rate-problem rate round))
      "expected a procedure or a list of rates"))

(define rates/c
  (rename-contract (if/c procedure?
                         (->i ([round exact-nonnegative-integer?]) [rate (round) (rate/c round)])
                         (explained 'rates/c rates-problem))
                   'rates/c))

(define eval-history/c
  (flat-named-contract 'eval-history/c
                       (listof (cons/c string? (listof (cons/c string? (listof flonum?)))))))

(define (param-problem entry)
  (match entry
    [(cons (or (? string?) (? symbol?) (? keyword?))
           (or (? string?) (? symbol?) (? keyword?) (? real?) (? boolean?)))
     #f]
    [(list key value) (~a (~s entry) " is a list; write " (~s (cons key value)))]
    [_ (~a (~s entry) " is not a name paired with a string, symbol, number or boolean")]))

(define (params-problem params)
  (if (or (not params) (hash? params) (list? params))
      (ormap param-problem (params->pairs params))
      "expected a hash or an association list"))

;; XGBoost refuses #f for each of these keys, whatever the booster.
(define (fit-params-problem params)
  (and (hash? params)
       (hash-has-key? params 'n-estimators)
       (ormap (lambda (key) (not (hash-ref params key #t)))
              '(device learning-rate n-jobs reg-alpha reg-lambda))
       "this is for xgb-regressor-fit or xgb-classifier-fit; leave out n-estimators and each #f"))

(define params/c
  (explained 'params/c (lambda (params) (or (fit-params-problem params) (params-problem params)))))
