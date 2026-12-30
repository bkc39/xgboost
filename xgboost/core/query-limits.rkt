#lang racket/base

;; Data that XGBoost takes and cannot train on, or score.

(require (only-in ffi/vector u32vector-length u32vector-ref)
         (only-in "../foreign.rkt" dmatrix-get-uint-info dmatrix-rows)
         (only-in "../foreign/dmatrix/metadata.rkt" dmatrix-float-info-length)
         (only-in "booster.rkt"
                  booster-metrics
                  booster-objective
                  booster-outputs
                  gblinear?
                  param-value->string)
         (only-in "input.rkt" counted refuse subject-who))

(provide check-label-width
         check-labels
         check-queries
         check-scored-labels
         labeled?
         linear?
         matrix-labels-per-row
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
  (define weights (dmatrix-float-info-length dtrain "weight"))
  (define rows (dmatrix-rows dtrain))
  (unless (or (zero? weights) (= weights rows) (not (gblinear? b #:who who)))
    (raise-arguments-error who no-query-weights "weights" weights "rows" rows)))

;; #f without labels, or without rows.
(define (matrix-labels-per-row dm)
  (define labels (dmatrix-float-info-length dm "label"))
  (define rows (dmatrix-rows dm))
  (and (positive? labels) (positive? rows) (quotient labels rows)))

(define (labeled? dm)
  (for/or ([field (in-list '("label" "label_lower_bound" "label_upper_bound"))])
    (positive? (dmatrix-float-info-length dm field))))

;; One label may go with several outputs, as for quantiles; XGBoost checks that. Some
;; metrics would read as many predictions as there are labels, past their end.
(define (check-label-width s b dm)
  (define labels (matrix-labels-per-row dm))
  (when (and labels (> labels 1))
    (define outputs (booster-outputs b #:who (subject-who s)))
    (unless (= labels outputs)
      (refuse s
              (format "has ~a labels for each row, the model ~a"
                      labels
                      (counted outputs "output" "outputs"))))))

;; XGBoost looks up each label by one index in these metrics, which goes past the end of the
;; labels, and of the weights, where a row has several.
(define (one-label-metric? name)
  (regexp-match? #rx"^(ams@|cox-nloglik$)" name))

;; A callback, objective or metric may change the labels of a set and the metrics, so this
;; comes right before each scoring.
(define (check-scored-labels s b dm)
  (define labels (matrix-labels-per-row dm))
  (when (and labels (> labels 1))
    (check-label-width s b dm)
    (define metric (findf one-label-metric? (booster-metrics b #:who (subject-who s))))
    (when metric
      (refuse s
              (format "has ~a labels for each row, and the metric ~a takes one" labels metric)))))

;; For some objectives, XGBoost would train trees without a split.
(define (check-labels who b dtrain)
  (unless (or (zero? (dmatrix-rows dtrain)) (labeled? dtrain))
    (raise-arguments-error who "the objective needs labels, and the data has none"
                           "objective" (booster-objective b #:who who))))

;; own-objective?: whether the gradient is not from the objective of `b`.
(define (check-queries who b dtrain #:own-objective? [own-objective? #f])
  (define bounds (dmatrix-get-uint-info dtrain "group_ptr"))
  (unless (zero? (u32vector-length bounds))
    (unless own-objective?
      (check-empty-query who b bounds))
    (check-query-weights who b dtrain)))
