#lang racket/base

;; The contracts of queries, and of the weights of data that may have them.

(require (only-in racket/format ~a)
         (only-in racket/list index-of remove-duplicates)
         (only-in "input-contracts.rkt"
                  agrees
                  count-problem
                  explained
                  given
                  ids?
                  row-values-problem
                  source-X
                  source-rows)
         (only-in "input.rkt" cells->list column-name? numbers-length numbers?)
         (only-in "query-limits.rkt" linear? needs-rows? no-empty-query no-query-weights)
         (only-in "row-values.rkt" integer-cells))

(provide eval-queries-agree
         group-problem
         group/c
         has-queries
         qid-problem
         query-count
         weights-problem
         weights/c)

;; objective: that of a training on these queries, or #f.
(define (group-problem src v #:objective [objective #f])
  (define cells (and (ids? v) (integer-cells v #f)))
  (define sizes (and cells (cells->list cells)))
  (cond
    [(not (and sizes (andmap exact-nonnegative-integer? sizes)))
     "expected a sequence of group sizes, which are non-negative integers"]
    [(not (memv (source-rows src) (list #f (apply + sizes))))
     (~a "the group sizes sum to " (apply + sizes) ", but there are " (source-rows src) " rows")]
    [(and objective (needs-rows? objective) (index-of sizes 0))
     => (lambda (query) (~a "query " query " has no rows, and " no-empty-query))]
    [else #f]))

(define (group/c src #:objective [objective #f] #:optional? [optional? #t])
  (explained 'group/c
             (lambda (v)
               (and (or v (not optional?)) (group-problem src v #:objective objective)))))

(define (qid-problem src v)
  (row-values-problem src v #:valid? ids? #:optional? #f))

;; The number of queries, or #f where the ids are refused when they are read.
(define (count-queries src qid)
  (define cells (integer-cells qid (source-X src)))
  (define ids (and cells (cells->list cells)))
  (and ids
       (andmap exact-integer? ids)
       (or (null? ids) (apply <= ids))
       (length (remove-duplicates ids))))

;; The number of queries of data with this #:group or #:qid, 'unknown where that is refused
;; when it is read, or `otherwise` for data with neither.
(define (query-count src group qid otherwise)
  (cond
    [(given group) => numbers-length]
    [(given qid) => (lambda (ids) (or (count-queries src ids) 'unknown))]
    [else otherwise]))

;; groups: the number of groups, 'unknown, or #f for a matrix without them.
(define (weights-problem src groups v #:optional? [optional? #t])
  (cond
    [(or (not groups) (and optional? (not v)))
     (row-values-problem src v #:optional? optional?)]
    [(column-name? v) "a column has a weight per row; ranking data has one per group"]
    [(not (numbers? v)) "expected a sequence with one weight per group"]
    [(eq? groups 'unknown) #f]
    [else (count-problem (numbers-length v) groups "groups")]))

;; booster: the one that a training on this data makes, or #f.
(define (weights/c src
                   #:group [group #f]
                   #:qid [qid #f]
                   #:groups [groups #f]
                   #:booster [booster #f]
                   #:optional? [optional? #t])
  (define n (query-count src group qid groups))
  (define (linear-problem v)
    (and v
         booster
         (linear? booster)
         (exact-integer? n)
         (not (equal? n (source-rows src)))
         no-query-weights))
  (explained 'weights/c
             (lambda (v)
               (or (weights-problem src n v #:optional? optional?) (linear-problem v)))))

(define (has-queries group qid)
  (agrees (and (not (or (given group) (given qid))) "a ranker needs #:group or #:qid")))

(define (eval-queries-agree eval-set group qid)
  (agrees
   (cond
     [(null? (or (given eval-set) '())) #f]
     [(and (given group) (given qid))
      "#:eval-group and #:eval-qid describe the same thing; give one"]
     [(or (given group) (given qid)) #f]
     [else "#:eval-set needs #:eval-group or #:eval-qid"])))
