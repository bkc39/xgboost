#lang racket/base

;; Data for cross-validation, whole or the rows of a fold.

;; test-runtime first: it pins OpenMP before the FFI loads.
(require "../private/test-runtime.rkt" ;; noqa
         (only-in racket/list range)
         (only-in racket/match match-define)
         (only-in "../main.rkt" dmatrix))

(provide classes
         complement
         data
         labels
         n
         queries-of
         query-rows
         query-weights
         quiet
         ranking-data
         ranking-params
         rows
         values-at
         weighted-ranking-data
         weights)

(define n 60)

(define (row i)
  (for/list ([factor (in-list '(7 11 13))])
    (/ (modulo (* i factor) 17) 4.0)))
(define rows (build-list n row))
(define (value i)
  (match-define (list a b _) (row i))
  (define noise (/ (modulo (* i 29) 7) 8.0))
  (+ (* 2.0 a) (- b) noise))
(define labels (build-list n value))
(define classes (for/list ([i (in-range n)]) (modulo (+ (quotient i 5) (* i i)) 3)))
(define data (dmatrix rows #:labels labels))

(define quiet '((verbosity . 0) (max_depth . 2) (nthread . 1)))

(define (values-at values indexes)
  (for/list ([i (in-list indexes)]) (list-ref values i)))

(define (complement test [size n])
  (remove* test (range size)))

(define weights (for/list ([i (in-range n)]) (/ (add1 (modulo (* i 5) 9)) 4.0)))

(define sizes '(3 7 1 5 9 2 6 4 8 5 7 3))
(define query-weights '(1.0 2.5 0.5 3.0 1.5 0.25 2.0 1.0 4.0 0.75 1.25 3.5))
(define grades (for/list ([i (in-range n)]) (modulo (quotient (* i i) 3) 4)))
(define ranking-params (append '((objective . "rank:ndcg") (eval_metric . "ndcg@3")) quiet))

(define starts
  (for/fold ([starts '(0)] #:result (reverse starts)) ([size (in-list sizes)])
    (cons (+ size (car starts)) starts)))
(define (query-rows query)
  (range (list-ref starts query) (list-ref starts (add1 query))))
(define (queries-of indexes)
  (for/list ([query (in-range (length sizes))]
             #:when (memv (list-ref starts query) indexes))
    query))

(define ((ranking-part #:weighted? weighted?) indexes)
  (define queries (queries-of indexes))
  (dmatrix (values-at rows indexes)
           #:labels (values-at grades indexes)
           #:group (values-at sizes queries)
           #:weights (and weighted? (values-at query-weights queries))))

(define ranking-data (ranking-part #:weighted? #f))
(define weighted-ranking-data (ranking-part #:weighted? #t))
