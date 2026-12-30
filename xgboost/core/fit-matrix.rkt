#lang racket/base

;; The matrices that an estimator trains with and scores. They are of bins where that saves
;; memory and XGBoost gives the same trees and scores for them as for the values, and else of
;; the values.

(require (only-in ffi/vector f32vector-length f32vector-ref u32vector-length)
         (only-in racket/dict in-dict)
         (only-in racket/flonum ->fl fl+ fl< fl= flvector-ref for/flvector)
         (only-in racket/match match match-define)
         (only-in "../foreign.rkt" dmatrix-cols dmatrix-get-uint-info dmatrix-rows)
         (only-in "../foreign/dmatrix/metadata.rkt" dmatrix-float-info-length)
         (only-in "../foreign/scan.rkt" f32vector-has-values?)
         (only-in "booster.rkt" param-key->string param-value->string)
         "categories.rkt"
         "constructor.rkt"
         (only-in "dmatrix.rkt" dense->dmatrix)
         (only-in "features.rkt" check-width)
         "input.rkt"
         "quantile.rkt")

(provide fit-matrix)

(define (params-by-name params)
  (for/hash ([(key value) (in-dict params)])
    (values (param-key->string key) value)))

;; -> #f if XGBoost cannot train on bins with these parameters, or may not grow the same
;; trees, or if it refuses the parameters.
(define (params->max-bin params)
  (define given (params-by-name params))
  (define (among? key default accepted)
    (member (param-value->string (hash-ref given key default)) accepted))
  (define max-bin (hash-ref given "max_bin" 256))
  (and (among? "booster" "gbtree" '("gbtree" "dart"))
       (among? "tree_method" "auto" '("auto" "hist"))
       (for/and ([key (in-list '("updater" "process_type" "sparse_threshold"))])
         (not (hash-has-key? given key)))
       (max-bin? max-bin)
       max-bin))

;; -> #f for all threads.
(define (params->nthread params)
  (match (hash-ref (params-by-name params) "nthread" #f)
    [(? exact-positive-integer? nthread) nthread]
    [_ #f]))

;; Whether each value is finite and below the last edge of its feature, or missing. XGBoost puts
;; one past that edge into the last bin, but a tree may split at the edge, which is only to be
;; told from the value. It refuses to make bins from an infinity, but scores one.
(define (within-bins? data dm)
  (match-define (dense values _nrow ncol _names _types _categories marker) data)
  (define codes (coding-features (matrix-coding dm)))
  (define limits
    (for/flvector #:length ncol ([edge (in-vector (last-edges dm))] [j (in-naturals)])
      (if (memv j codes) (fl+ edge 1.0) edge)))
  (define n (f32vector-length values))
  (let loop ([i 0] [j 0])
    (cond
      [(= i n) #t]
      [(= j ncol) (loop i 0)]
      [else
       (define x (f32vector-ref values i))
       (and (or (fl< -inf.0 x (flvector-ref limits j)) (not (fl= x x)) (fl= x marker))
            (loop (add1 i) (add1 j)))])))

;; Whether XGBoost makes the bins `dm` of training data from the values too, and trains and
;; scores the same on both. The last edges are above the values of all rows with a weight.
;; When it makes bins from values, it takes as many weights as rows for those of the rows, also
;; if they are of queries.
(define (sound-weights? data dm)
  (define weights (dmatrix-float-info-length dm "weight"))
  (define queries (u32vector-length (dmatrix-get-uint-info dm "group_ptr")))
  (or (zero? weights)
      (and (or (zero? queries) (not (= weights (dmatrix-rows dm))))
           (within-bins? data dm))))

;; Of the cells that have a value. With fewer, bins save little memory, and to make them may
;; take as long as the training.
(define least-share 1/5)

;; ref: the matrix whose bins the data would get, all of them, or #f.
(define (worth-bins? data ref)
  (define values (dense-values data))
  (define least (ceiling (* least-share (f32vector-length values))))
  (f32vector-has-values? values
                         (if ref (max least (edge-count ref)) least)
                         (dense-missing data)))

;; ref: for an evaluation set, the matrix of the training data.
(define-constructor (fit-matrix X
                                #:params params
                                #:ncol [ncol #f]
                                #:columns [columns #f]
                                #:missing [missing +nan.0]
                                #:categorical [categorical #f]
                                #:unseen-category [unseen-category 'error]
                                #:ref [ref #f])
  #:subject (s "X")
  #:feature-types types
  #:columns-of X used
  (define data
    (read-data s X (if ref (matrix-coding ref) uncoded)
               #:requested categorical
               #:unseen-category unseen-category
               #:ncol ncol
               #:columns columns
               #:exclude used
               #:missing missing))
  (when ref
    (check-width s (dmatrix-cols ref) (dense-ncol data)))
  (define (create set-metadata!)
    (define (from-bins max-bin)
      (dense->quantile-dmatrix data set-metadata!
                               #:who (subject-who s)
                               #:max-bin max-bin
                               #:ref ref
                               #:nthread (params->nthread params)))
    (define (from-values)
      (define dm (dense->dmatrix data))
      (set-metadata! dm)
      dm)
    (define (sound dm)
      (and (sound-weights? data dm) dm))
    (define max-bin (params->max-bin params))
    (or (and max-bin
             (or (not ref) (quantile-dmatrix? ref))
             (worth-bins? data ref)
             (if ref
                 (and (within-bins? data ref) (from-bins max-bin))
                 (sound (from-bins max-bin))))
        (from-values)))
  (creation create (dense-names data) (dense-types data)))
