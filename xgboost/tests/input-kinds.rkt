#lang racket/base

;; The same matrix, given as a list of rows, in every form the API reads.

(require (only-in datasets/core dataset-missing dataset-table)
         ffi/vector
         (only-in polars dataframe polars-null series)
         (only-in racket/flonum for/flvector)
         (only-in racket/list append*)
         (only-in racket/math nan?))

(provide (struct-out kind)
         column-names
         data-kinds
         kind-input
         rows->columns
         rows->csc
         rows->csr
         rows->dataframe
         rows->table)

;; convert: a list of rows of numbers and NaN -> X; flat?: X needs #:ncol.
(struct kind (name convert flat? named?))

(define (columns-of rows)
  (apply map list rows))

(define (column-names rows)
  (for/list ([i (in-range (length (car rows)))])
    (format "x~a" i)))

(define ((nan->missing missing) x)
  (if (nan? x) missing (real->double-flonum x)))

(define (rows->dataframe rows [names (column-names rows)])
  (dataframe (for/list ([column (in-list (columns-of rows))]
                        [name (in-list names)])
               (series (map (nan->missing polars-null) column) #:name name))))

(define (rows->table rows [names (column-names rows)])
  (dataset-table names
                 (for/list ([column (in-list (columns-of rows))])
                   (map (nan->missing dataset-missing) column))))

(define (->flvector xs)
  (for/flvector #:length (length xs) ([x (in-list xs)])
    (real->double-flonum x)))

(define (flonums xs)
  (map real->double-flonum xs))

(define data-kinds
  (list (kind 'list-rows values #f #f)
        (kind 'vector-rows (lambda (rows) (list->vector (map list->vector rows))) #f #f)
        (kind 'flvector-rows
              (lambda (rows) (map ->flvector rows))
              #f #f)
        (kind 'f32vector (lambda (rows) (list->f32vector (flonums (append* rows)))) #t #f)
        (kind 'flvector (lambda (rows) (->flvector (append* rows))) #t #f)
        (kind 'dataframe rows->dataframe #f #t)
        (kind 'dataset-table rows->table #f #t)))

;; -> X and its #:ncol, which is #f where X does not need one.
(define (kind-input k rows)
  (values ((kind-convert k) rows)
          (and (kind-flat? k) (length (car rows)))))

(define (rows->columns rows)
  (map (lambda (column) (list->f32vector (flonums column))) (columns-of rows)))

;; Compressed rows without the missing entries: offsets, indices and values.
(define (rows->csr rows)
  (define present
    (for/list ([row (in-list rows)])
      (for/list ([x (in-list row)] [j (in-naturals)] #:unless (nan? x)) (cons j x))))
  (values (list->u64vector
           (for/fold ([offsets '(0)] #:result (reverse offsets)) ([row (in-list present)])
             (cons (+ (car offsets) (length row)) offsets)))
          (list->u32vector (map car (append* present)))
          (list->f32vector (flonums (map cdr (append* present))))))

(define (rows->csc rows)
  (rows->csr (columns-of rows)))
