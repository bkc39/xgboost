#lang racket/base

;; High-level DMatrix construction and metadata.
;;
;; `dmatrix` reads rows, tables, DataFrames and flat vectors; the remaining
;; constructors cover CSR / CSC / columnar / URI inputs.  The metadata accessors
;; expose labels, weights, group info, and feature names/types as Racket values.

(require (for-syntax racket/base)
         ffi/vector
         (only-in json jsexpr->string)
         (only-in racket/match match match-define)
         (only-in racket/string string-join string-split)
         syntax/parse/define
         (only-in threading ~>)
         (prefix-in foreign:
                    (except-in "../foreign.rkt" dmatrix-create-from-csc dmatrix-create-from-csr))
         (prefix-in foreign:
                    (only-in "../foreign/dmatrix/create.rkt"
                             dmatrix-create-from-csc
                             dmatrix-create-from-csr))
         (only-in "../foreign/structs.rkt" dmatrix-impl-categories set-dmatrix-impl-categories!)
         "categories.rkt"
         "input.rkt"
         "row-values.rkt")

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

(define (set-floats! dm field values)
  (unless (zero? (f32vector-length values))
    (foreign:dmatrix-set-float-info! dm field values)))

(define (set-row-values! s dm field v X accept)
  (set-floats! dm field (row-values->f32vector s v X accept)))

(define (set-margins! s dm v X)
  (set-floats! dm "base_margin" (margins->f32vector s v X)))

(define (set-labels! s dm v X)
  (set-floats! dm "label" (labels->f32vector s v X)))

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
;; keywords. `s` is bound to the subject of errors about the matrix, which are of
;; the argument `about`, and `types` to the value of #:feature-types. With
;; #:columns-of, the keywords may name columns of `X`: `used` is bound to those, and
;; `create` gives the names and types of the others after the matrix.
(define-syntax-parse-rule (define-constructor (name:id formal ...) ;; noqa
                            #:subject (s:id about:str)
                            #:feature-types types:id
                            (~optional (~seq #:columns-of X:expr used:id))
                            create:expr ...+)
  (define (name formal ... ;; noqa
                #:subject [s (subject 'name about '())]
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
    (define-values (dm column-names column-types)
      (~? (let ([used (used-columns labels weights base-margin qid lower upper)]) ;; noqa
            create ...)
          (values (let () create ...) #f #f)))
    (define data (~? X #f))
    (define (argument keyword)
      (struct-copy subject s [what keyword]))
    (define (set-when! keyword field v accept)
      (when v
        (set-row-values! (argument keyword) dm field v data accept)))
    (when (and column-names (not names))
      (check-column-names s column-names))
    (when labels
      (set-labels! (argument "#:labels") dm labels data))
    (when group
      (set-integers! (argument "#:group") dm "group" group data))
    (when qid
      (set-integers! (argument "#:qid") dm "qid" qid data #:nondecreasing? #t))
    (set-when! "#:weights" "weight" weights 'nonnegative)
    (when base-margin
      (set-margins! (argument "#:base-margin") dm base-margin data))
    (set-when! "#:label-lower-bound" "label_lower_bound" lower 'bound)
    (set-when! "#:label-upper-bound" "label_upper_bound" upper 'bound)
    (set-when! "#:feature-weights" "feature_weights" feature-weights 'nonnegative)
    (for ([field (in-list '("feature_name" "feature_type"))]
          [info (in-list (list (or names column-names) (or types column-types)))]
          #:when info)
      (foreign:dmatrix-set-feature-info! dm field info))
    dm))

;; XGBoost refuses a dense matrix without rows, but not a sparse one.
(define (dense->dmatrix data)
  (match-define (dense values nrow ncol _names _types categories missing) data)
  (define dm
    (if (zero? nrow)
        (foreign:dmatrix-create-from-csr (u64vector 0) (u32vector) (f32vector) ncol)
        (foreign:dmatrix-create-from-mat values nrow ncol missing)))
  (set-dmatrix-impl-categories! dm categories)
  dm)

(define-constructor (dmatrix X
                             #:ncol [ncol #f]
                             #:columns [columns #f]
                             #:missing [missing +nan.0]
                             #:categorical [categorical #f]
                             #:unseen-category [unseen-category 'error]
                             #:features [features uncoded])
  #:subject (s "X")
  #:feature-types types
  #:columns-of X used
  (define data
    (read-data s X (if types (coding (types->codes types) '() '()) features)
               #:requested categorical
               #:unseen-category unseen-category
               #:ncol ncol
               #:columns columns
               #:exclude used
               #:missing missing))
  (values (dense->dmatrix data) (dense-names data) (dense-types data)))

(define-constructor (csr->dmatrix indptr indices values ncol #:missing [missing +nan.0])
  #:subject (s "values")
  #:feature-types types
  (check-values s values missing)
  (begin0 (foreign:dmatrix-create-from-csr indptr indices values ncol (missing->flonum missing)
                                           #:who (subject-who s))
          (check-csr-codes s indptr indices values (types->codes types) missing)))

(define-constructor (csc->dmatrix indptr indices values nrow #:missing [missing +nan.0])
  #:subject (s "values")
  #:feature-types types
  (check-values s values missing)
  (begin0 (foreign:dmatrix-create-from-csc indptr indices values nrow (missing->flonum missing)
                                           #:who (subject-who s))
          (check-csc-codes s indptr indices values (types->codes types) missing)))

(define-constructor (columns->dmatrix columns #:missing [missing +nan.0])
  #:subject (s "columns")
  #:feature-types types
  (check-columns s columns missing)
  (check-column-codes s columns (types->codes types) missing)
  (foreign:dmatrix-create-from-columnar columns (missing->flonum missing)))

(define (uri? v)
  (and (string? v) (regexp-match? #rx"://" v)))

;; XGBoost reads a name as UTF-8, but Racket loses what is not ASCII in the locale "C".
(define (call-with-utf-8-paths thunk)
  (parameterize ([current-locale #f])
    (thunk)))

;; XGBoost ends the name of a file at a "#", and that of a text file also at a "?" or a ";".
(define (file->uri file #:text? text?)
  (define complete (path->string (path->complete-path file)))
  (match (regexp-match (if text? #rx"[#?;]" #rx"#") complete)
    [(list character)
     (raise-arguments-error 'uri->dmatrix
                            "XGBoost cannot read a file with this character in its path"
                            "character" character
                            "path" complete)]
    [_ complete]))

(define (uri->dmatrix uri-or-path
                      #:format [fmt #f]
                      #:silent? [silent? #t])
  (define base
    (call-with-utf-8-paths
     (lambda ()
       (match uri-or-path
         [(? uri?) uri-or-path]
         [(or (? path?) (? file-exists?)) (file->uri uri-or-path #:text? fmt)]
         [(regexp #rx"^([^?#]*)(.*)$" (list _ files query))
          (define uris
            (for/list ([file (in-list (string-split files ";"))])
              (file->uri file #:text? #t)))
          (string-join uris ";" #:after-last query)]))))
  (define uri (if fmt (string-append base "?format=" fmt) base))
  (~> (hasheq 'uri uri 'silent (if silent? 1 0))
      jsexpr->string
      foreign:dmatrix-create-from-uri))

(define (dmatrix->list dm)
  (foreign:dmatrix->list dm))

(define (dmatrix-show dm [port (current-output-port)])
  (foreign:dmatrix-show dm port))

(define (dmatrix-slice dm indices #:allow-groups? [allow-groups? #f])
  (foreign:dmatrix-slice dm indices #:allow-groups? allow-groups?))

(define (dmatrix-save-binary! dm path #:silent? [silent? #t])
  (define uri-or-path
    (if (uri? path)
        path
        (call-with-utf-8-paths (lambda () (path->complete-path path)))))
  (foreign:dmatrix-save-binary! dm uri-or-path #:silent? silent?))

(define-syntax-parse-rule (define-float-setter name:id field:str accept:expr) ;; noqa
  (define (name dm xs) ;; noqa
    (set-row-values! (subject 'name "xs" '()) dm field xs #f accept)))

(define-float-setter dmatrix-set-weight! "weight" 'nonnegative)
(define-float-setter dmatrix-set-label-lower-bound! "label_lower_bound" 'bound)
(define-float-setter dmatrix-set-label-upper-bound! "label_upper_bound" 'bound)

(define (dmatrix-set-label! dm xs)
  (set-labels! (subject 'dmatrix-set-label! "xs" '()) dm xs #f))

(define (dmatrix-set-base-margin! dm xs)
  (set-margins! (subject 'dmatrix-set-base-margin! "xs" '()) dm xs #f))

(define (dmatrix-set-group! dm sizes)
  (set-integers! (subject 'dmatrix-set-group! "sizes" '()) dm "group" sizes #f))

(define (dmatrix-set-feature-names! dm names)
  (foreign:dmatrix-set-feature-info! dm "feature_name" names))

(define (dmatrix-set-feature-types! dm types)
  (define s (subject 'dmatrix-set-feature-types! "types" '()))
  (define old-codes (coding-features (matrix-coding dm)))
  (define codes (types->codes types))
  (unless (or (null? (dmatrix-impl-categories dm)) (equal? codes old-codes))
    (refuse s "would change which features of a DMatrix with categories are \"c\""
            "\"c\" now" old-codes
            "\"c\" then" codes))
  (check-matrix-codes (struct-copy subject s [what "dm"]) dm (remv* old-codes codes))
  (foreign:dmatrix-set-feature-info! dm "feature_type" types))

(define (get-float-info-list dm field)
  (f32vector->list (foreign:dmatrix-get-float-info dm field)))

;; A number for each row, or a list of them where each row has several.
(define (get-rows dm field)
  (define numbers (foreign:dmatrix-get-float-info dm field))
  (define n (f32vector-length numbers))
  (define rows (foreign:dmatrix-rows dm))
  (nested numbers (if (> n rows 0) (list rows (quotient n rows)) (list n))))

(define (dmatrix-label dm) (get-rows dm "label"))
(define (dmatrix-weight dm) (get-float-info-list dm "weight"))
(define (dmatrix-base-margin dm) (get-rows dm "base_margin"))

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
