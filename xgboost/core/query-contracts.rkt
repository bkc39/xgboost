#lang racket/base

;; The contracts of queries, and of the weights of data that may have them.

(require (only-in racket/format ~a)
         (only-in "input-contracts.rkt"
                  count-problem
                  explained
                  given
                  ids?
                  row-values-problem
                  source-X
                  source-rows)
         (only-in "input.rkt" cells->list column-name? integer-cells numbers-length numbers?))

(provide group/c
         weights/c)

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
