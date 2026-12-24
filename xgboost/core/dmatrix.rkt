#lang racket/base

;; High-level DMatrix construction and metadata.
;;
;; `dmatrix` reads rows, tables, DataFrames and flat vectors; the remaining
;; constructors cover CSR / CSC / columnar / URI inputs.  The metadata accessors
;; expose labels, weights, group info, and feature names/types as Racket values.

(require ffi/vector
         (only-in racket/match match-define)
         syntax/parse/define
         (prefix-in foreign: "../foreign.rkt")
         "input.rkt")

(provide dense->dmatrix
         dmatrix
         csr->dmatrix
         csc->dmatrix
         columns->dmatrix
         uri->dmatrix
         dmatrix->list
         dmatrix-show
         dmatrix-slice
         dmatrix-save-binary!
         dmatrix-set-label!
         dmatrix-set-weight!
         dmatrix-set-base-margin!
         dmatrix-set-label-lower-bound!
         dmatrix-set-label-upper-bound!
         dmatrix-set-group!
         dmatrix-set-feature-names!
         dmatrix-set-feature-types!
         dmatrix-label
         dmatrix-weight
         dmatrix-base-margin
         dmatrix-group-ptr
         dmatrix-feature-names
         dmatrix-feature-types
         dmatrix-quantile-cut)

(define (set-floats! s dm field v X accept)
  (define values (row-values->f32vector s v X accept))
  (unless (zero? (f32vector-length values))
    (foreign:dmatrix-set-float-info! dm field values)))

(define (set-integers! s dm field v X #:nondecreasing? [nondecreasing? #f])
  (define values (row-values->u32vector s v X #:nondecreasing? nondecreasing?))
  (unless (zero? (u32vector-length values))
    (foreign:dmatrix-set-uint-info! dm field values)))

(define (check-column-names s names)
  (for ([name (in-list names)])
    (define problem (name-problem name))
    (when problem
      (refuse s (string-append "has a column whose name " problem ", which XGBoost does not allow")
              "column" name))))

;; Defines a function that creates a DMatrix and gives it the metadata of its
;; keywords. `create` gives the matrix, and its column names and types or #f;
;; `used` is bound to the columns that the keywords name.
(define-syntax-parse-rule (define-constructor (name:id formal ...) (used:id s:expr X:expr) ;; noqa
                            create:expr ...+)
  (define (name formal ... ;; noqa
                #:labels [labels #f]
                #:weights [weights #f]
                #:base-margin [base-margin #f]
                #:group [group #f]
                #:qid [qid #f]
                #:label-lower-bound [lower #f]
                #:label-upper-bound [upper #f]
                #:feature-names [names #f]
                #:feature-types [types #f]
                #:feature-weights [feature-weights #f])
    (define used (used-columns labels weights base-margin qid lower upper)) ;; noqa
    (define-values (dm column-names column-types) (let () create ...))
    (define (argument keyword)
      (struct-copy subject s [what keyword]))
    (define (set-when! keyword field v accept)
      (when v
        (set-floats! (argument keyword) dm field v X accept)))
    (unless (or names (not column-names))
      (check-column-names s column-names))
    (set-when! "#:labels" "label" labels 'finite)
    (when group
      (set-integers! (argument "#:group") dm "group" group X))
    (when qid
      (set-integers! (argument "#:qid") dm "qid" qid X #:nondecreasing? #t))
    (set-when! "#:weights" "weight" weights 'nonnegative)
    (set-when! "#:base-margin" "base_margin" base-margin 'finite)
    (set-when! "#:label-lower-bound" "label_lower_bound" lower 'bound)
    (set-when! "#:label-upper-bound" "label_upper_bound" upper 'bound)
    (set-when! "#:feature-weights" "feature_weights" feature-weights 'nonnegative)
    (for ([field (in-list '("feature_name" "feature_type"))]
          [info (in-list (list (or names column-names) (or types column-types)))]
          #:when info)
      (foreign:dmatrix-set-feature-info! dm field info))
    dm))

(define (without-names dm)
  (values dm #f #f))

;; XGBoost refuses a dense matrix without rows, but not a sparse one.
(define (dense->dmatrix data missing)
  (match-define (dense values nrow ncol _names _types) data)
  (if (zero? nrow)
      (foreign:dmatrix-create-from-csr (u64vector 0) (u32vector) (f32vector) ncol)
      (foreign:dmatrix-create-from-mat values nrow ncol (missing->flonum missing))))

(define-constructor (dmatrix X
                             #:ncol [ncol #f]
                             #:columns [columns #f]
                             #:missing [missing +nan.0]
                             #:subject [s (subject 'dmatrix "X" '())])
  (used s X)
  (define data
    (data->dense s X #:ncol ncol #:columns columns #:exclude used #:missing missing))
  (values (dense->dmatrix data missing) (dense-names data) (dense-types data)))

(define-constructor (csr->dmatrix indptr indices values ncol #:missing [missing +nan.0])
  (_used (subject 'csr->dmatrix "values" '()) #f)
  (check-values 'csr->dmatrix "values" values missing)
  (without-names
   (foreign:dmatrix-create-from-csr indptr indices values ncol (missing->flonum missing))))

(define-constructor (csc->dmatrix indptr indices values nrow #:missing [missing +nan.0])
  (_used (subject 'csc->dmatrix "values" '()) #f)
  (check-values 'csc->dmatrix "values" values missing)
  (without-names
   (foreign:dmatrix-create-from-csc indptr indices values nrow (missing->flonum missing))))

(define-constructor (columns->dmatrix columns #:missing [missing +nan.0])
  (_used (subject 'columns->dmatrix "columns" '()) #f)
  (check-columns 'columns->dmatrix columns missing)
  (without-names (foreign:dmatrix-create-from-columnar columns (missing->flonum missing))))

(define (uri->dmatrix uri-or-path
                      #:format [fmt #f]
                      #:silent? [silent? #t])
  (define base
    (cond [(path? uri-or-path) (path->string uri-or-path)]
          [else uri-or-path]))
  (define uri (if fmt (format "~a?format=~a" base fmt) base))
  (define cfg
    (format "{\"uri\":~s,\"silent\":~a}" uri (if silent? 1 0)))
  (foreign:dmatrix-create-from-uri cfg))

(define (dmatrix->list dm)
  (foreign:dmatrix->list dm))

(define (dmatrix-show dm [port (current-output-port)])
  (foreign:dmatrix-show dm port))

(define (dmatrix-slice dm indices #:allow-groups? [allow-groups? #f])
  (foreign:dmatrix-slice dm indices #:allow-groups? allow-groups?))

(define (dmatrix-save-binary! dm path #:silent? [silent? #t])
  (foreign:dmatrix-save-binary! dm path #:silent? silent?))

(define ((float-setter who field accept) dm xs)
  (set-floats! (subject who "xs" '()) dm field xs #f accept))

(define dmatrix-set-label! (float-setter 'dmatrix-set-label! "label" 'finite))
(define dmatrix-set-weight! (float-setter 'dmatrix-set-weight! "weight" 'nonnegative))
(define dmatrix-set-base-margin! (float-setter 'dmatrix-set-base-margin! "base_margin" 'finite))
(define dmatrix-set-label-lower-bound!
  (float-setter 'dmatrix-set-label-lower-bound! "label_lower_bound" 'bound))
(define dmatrix-set-label-upper-bound!
  (float-setter 'dmatrix-set-label-upper-bound! "label_upper_bound" 'bound))

(define (dmatrix-set-group! dm sizes)
  (set-integers! (subject 'dmatrix-set-group! "sizes" '()) dm "group" sizes #f))

(define (dmatrix-set-feature-names! dm names)
  (foreign:dmatrix-set-feature-info! dm "feature_name" names))

(define (dmatrix-set-feature-types! dm types)
  (foreign:dmatrix-set-feature-info! dm "feature_type" types))

(define (get-float-info-list dm field)
  (f32vector->list (foreign:dmatrix-get-float-info dm field)))

(define (dmatrix-label dm) (get-float-info-list dm "label"))
(define (dmatrix-weight dm) (get-float-info-list dm "weight"))
(define (dmatrix-base-margin dm) (get-float-info-list dm "base_margin"))

(define (dmatrix-group-ptr dm)
  (define vec (foreign:dmatrix-get-uint-info dm "group_ptr"))
  (for/list ([i (in-range (u32vector-length vec))])
    (u32vector-ref vec i)))

(define (dmatrix-feature-names dm)
  (foreign:dmatrix-get-feature-info dm "feature_name"))

(define (dmatrix-feature-types dm)
  (foreign:dmatrix-get-feature-info dm "feature_type"))

(define (dmatrix-quantile-cut dm)
  (define-values (indptr data) (foreign:dmatrix-get-quantile-cut dm))
  (values (for/list ([i (in-range (u64vector-length indptr))])
            (u64vector-ref indptr i))
          data))
