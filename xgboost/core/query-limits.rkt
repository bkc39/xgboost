#lang racket/base

;; Queries that XGBoost 3.0.5 takes and cannot train on.

(require (only-in ffi/vector f32vector-length u32vector-length u32vector-ref)
         (only-in "../foreign.rkt" dmatrix-get-float-info dmatrix-get-uint-info dmatrix-rows)
         (only-in "booster.rkt" booster-objective gblinear? param-value->string))

(provide check-queries
         linear?
         needs-rows?
         no-empty-query
         no-query-weights)

;; The process would end.
(define (needs-rows? objective)
  (equal? (param-value->string objective) "rank:map"))

(define no-empty-query "the objective \"rank:map\" cannot train with one")

;; It would add up one weight for each row, past the end of the weights.
(define (linear? booster)
  (equal? (param-value->string booster) "gblinear"))

(define no-query-weights
  (string-append "the booster gblinear cannot train with a weight for each query; "
                 "leave out the weights, or train gbtree"))

(define (check-empty-query who b bounds)
  (define empty-query
    (for/first ([query (in-range (sub1 (u32vector-length bounds)))]
                #:when (= (u32vector-ref bounds query) (u32vector-ref bounds (add1 query))))
      query))
  (when (and empty-query (needs-rows? (booster-objective b #:who who)))
    (raise-arguments-error who
                           (string-append "a query has no rows, and " no-empty-query)
                           "query" empty-query)))

(define (check-query-weights who b dtrain)
  (define weights (f32vector-length (dmatrix-get-float-info dtrain "weight")))
  (define rows (dmatrix-rows dtrain))
  (unless (or (zero? weights) (= weights rows) (not (gblinear? b #:who who)))
    (raise-arguments-error who no-query-weights "weights" weights "rows" rows)))

;; own-objective?: whether the gradient is not from the objective of `b`.
(define (check-queries who b dtrain #:own-objective? [own-objective? #f])
  (define bounds (dmatrix-get-uint-info dtrain "group_ptr"))
  (unless (zero? (u32vector-length bounds))
    (unless own-objective?
      (check-empty-query who b bounds))
    (check-query-weights who b dtrain)))
