#lang racket/base

;; Queries that XGBoost 3.0.5 takes and cannot train on.

(require (only-in ffi/vector u32vector-length u32vector-ref)
         (only-in "../foreign.rkt" dmatrix-get-uint-info)
         (only-in "booster.rkt" booster-objective param-value->string))

(provide check-queries
         needs-rows?
         no-empty-query)

;; The process would end.
(define (needs-rows? objective)
  (equal? (param-value->string objective) "rank:map"))

(define no-empty-query "the objective \"rank:map\" cannot train with one")

(define (check-empty-query who b bounds)
  (define empty-query
    (for/first ([query (in-range (sub1 (u32vector-length bounds)))]
                #:when (= (u32vector-ref bounds query) (u32vector-ref bounds (add1 query))))
      query))
  (when (and empty-query (needs-rows? (booster-objective b #:who who)))
    (raise-arguments-error who
                           (string-append "a query has no rows, and " no-empty-query)
                           "query" empty-query)))

(define (check-queries who b dtrain)
  (define bounds (dmatrix-get-uint-info dtrain "group_ptr"))
  (unless (zero? (u32vector-length bounds))
    (check-empty-query who b bounds)))
