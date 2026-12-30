#lang racket/base

;; The constructors of a quantile DMatrix, which keeps the bin of each value.

(require ffi/vector
         (only-in racket/match match match-define)
         syntax/parse/define
         (prefix-in foreign: (only-in "../foreign.rkt" dmatrix-get-quantile-cut))
         (prefix-in foreign:
                    (only-in "../foreign/dmatrix/create.rkt"
                             quantile-dmatrix-create-from-columns
                             quantile-dmatrix-create-from-csc
                             quantile-dmatrix-create-from-csr
                             quantile-dmatrix-create-from-mat))
         (only-in "../foreign/structs.rkt"
                  quantile-dmatrix-impl-max-bin
                  quantile-dmatrix?
                  set-dmatrix-impl-categories!)
         "categories.rkt"
         "constructor.rkt"
         (only-in "dmatrix.rkt" dmatrix-feature-names dmatrix-feature-types)
         "input.rkt")

(provide columns->quantile-dmatrix
         csc->quantile-dmatrix
         csr->quantile-dmatrix
         dense->quantile-dmatrix
         edge-count
         largest-max-bin
         last-edges
         max-bin?
         quantile-dmatrix
         quantile-dmatrix-max-bin
         quantile-dmatrix?) ;; noqa

(define quantile-dmatrix-max-bin quantile-dmatrix-impl-max-bin)

(define largest-max-bin (sub1 (expt 2 31)))

(define (max-bin? v)
  (and (exact-integer? v) (<= 2 v largest-max-bin)))

(define (bins-of max-bin ref)
  (cond
    [max-bin max-bin]
    [ref (quantile-dmatrix-max-bin ref)]
    [else 256]))

(define (own-or-false strings)
  (and (pair? strings) strings))

(define (ref-names ref)
  (and ref (own-or-false (dmatrix-feature-names ref))))

(define (ref-types ref)
  (and ref (own-or-false (dmatrix-feature-types ref))))

;; Of all features.
(define (edge-count dm)
  (define-values (_starts edges) (foreign:dmatrix-get-quantile-cut dm))
  (f32vector-length edges))

;; -> a vector with the last edge of the bins of each feature.
(define (last-edges dm)
  (define-values (starts edges) (foreign:dmatrix-get-quantile-cut dm))
  (for/vector ([start-of-next (in-list (cdr (u64vector->list starts)))])
    (f32vector-ref edges (sub1 start-of-next))))

;; The bins of a categorical feature are the codes from 0 to the last one that the
;; rows of `ref` have, which may have more categories. -> a hash by feature.
(define (last-codes ref)
  (match (if ref (coding-features (matrix-coding ref)) '())
    ['() (hasheqv)]
    [features
     (define edges (last-edges ref))
     (for/hasheqv ([j (in-list features)])
       (values j (vector-ref edges j)))]))

;; Codes are not known to be those of the categories of `ref`.
(define (check-uncategorized s ref)
  (match (if ref (dmatrix-categories ref) '())
    ['() (void)]
    [(cons (cons name _) _)
     (refuse s "has no categories, but #:ref has; use quantile-dmatrix with a table or a DataFrame"
             "feature" name)]))

(define (dense->quantile-dmatrix data set-metadata!
                                 #:who who
                                 #:max-bin max-bin
                                 #:ref ref
                                 #:nthread nthread)
  (match-define (dense numbers nrow ncol _names _types categories marker) data)
  (define dm
    (foreign:quantile-dmatrix-create-from-mat numbers nrow ncol set-metadata!
                                              #:who who
                                              #:max-bin max-bin
                                              #:missing marker
                                              #:ref ref
                                              #:nthread nthread))
  (set-dmatrix-impl-categories! dm categories)
  dm)

(define-constructor (quantile-dmatrix X
                                      #:ncol [ncol #f]
                                      #:columns [columns #f]
                                      #:missing [missing +nan.0]
                                      #:categorical [categorical #f]
                                      #:unseen-category [unseen-category 'error]
                                      #:max-bin [max-bin #f]
                                      #:ref [ref #f]
                                      #:nthread [nthread #f])
  #:subject (s "X")
  #:feature-types types
  #:columns-of X used
  (unless (named-data? X)
    (check-uncategorized s ref))
  (define features
    (cond
      [ref (matrix-coding ref)]
      [types (coding (types->codes types) '() '())]
      [else uncoded]))
  (define data
    (read-data s X features
               #:requested (if ref 'none categorical)
               #:unseen-category unseen-category
               #:ncol ncol
               #:columns columns
               #:exclude used
               #:missing missing))
  (when ref
    (check-dense-codes s data (coding-features features) #:most (last-codes ref)))
  (define (create set-metadata!)
    (dense->quantile-dmatrix data set-metadata!
                             #:who (subject-who s)
                             #:max-bin (bins-of max-bin ref)
                             #:ref ref
                             #:nthread nthread))
  (creation create
            (or (dense-names data) (ref-names ref))
            (or (ref-types ref) (dense-types data))))

;; Defines a constructor from buffers of numbers and codes, which `foreign-create` takes.
;; `check` is the call that checks the numbers, and `check-codes` that of the codes of
;; the features `codes`, which has the keyword #:most added.
(define-syntax-parse-rule (define-buffer-constructor (name:id buffer:id ...) ;; noqa
                            #:about about:str
                            #:check (check:id buffer-of-numbers:id)
                            #:check-codes (check-codes:id buffer-of-codes:id ...)
                            #:create foreign-create:id)
  (define-constructor (name buffer ... ;; noqa
                            #:missing [missing +nan.0]
                            #:max-bin [max-bin #f]
                            #:ref [ref #f]
                            #:nthread [nthread #f])
    #:subject (s about)
    #:feature-types types
    (check s buffer-of-numbers missing)
    (check-uncategorized s ref)
    (define own-types (or types (ref-types ref)))
    (check-codes s buffer-of-codes ... (types->codes own-types) missing #:most (last-codes ref))
    (define (create set-metadata!)
      (foreign-create buffer ... set-metadata!
                      #:who (subject-who s)
                      #:max-bin (bins-of max-bin ref)
                      #:missing (missing->flonum missing)
                      #:ref ref
                      #:nthread nthread))
    (creation create (ref-names ref) own-types)))

(define-buffer-constructor (csr->quantile-dmatrix indptr indices values ncol) ;; noqa
  #:about "values"
  #:check (check-values values)
  #:check-codes (check-csr-codes indptr indices values)
  #:create foreign:quantile-dmatrix-create-from-csr)

(define-buffer-constructor (csc->quantile-dmatrix indptr indices values nrow) ;; noqa
  #:about "values"
  #:check (check-values values)
  #:check-codes (check-csc-codes indptr indices values)
  #:create foreign:quantile-dmatrix-create-from-csc)

(define-buffer-constructor (columns->quantile-dmatrix columns)
  #:about "columns"
  #:check (check-columns columns)
  #:check-codes (check-column-codes columns)
  #:create foreign:quantile-dmatrix-create-from-columns)
