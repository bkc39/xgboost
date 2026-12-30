#lang racket/base

;; Data that XGBoost takes and cannot train on, or score.

(require (only-in ffi/vector u32vector-length u32vector-ref)
         (only-in racket/match match-define)
         (only-in "../foreign.rkt" dmatrix-get-uint-info dmatrix-rows)
         (only-in "../foreign/dmatrix/metadata.rkt" dmatrix-float-info-length dmatrix-label-length)
         (only-in "booster.rkt"
                  booster-objective
                  booster-outputs
                  booster-scoring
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
  (define labels (dmatrix-label-length dm))
  (define rows (dmatrix-rows dm))
  (and (positive? labels) (positive? rows) (quotient labels rows)))

(define (labeled? dm)
  (for/or ([field (in-list '("label" "label_lower_bound" "label_upper_bound"))])
    (positive? (dmatrix-float-info-length dm field))))

;; XGBoost lets one label go with several outputs, as for quantiles.
(define (check-labels-fit s labels outputs)
  (unless (or (= labels 1) (= labels outputs))
    (refuse s
            (format "has ~a labels for each row, the model ~a"
                    labels
                    (counted outputs "output" "outputs")))))

(define (check-label-width s b dm)
  (define labels (matrix-labels-per-row dm))
  (when (and labels (> labels 1))
    (check-labels-fit s labels (booster-outputs b #:who (subject-who s)))))

;; In these metrics XGBoost looks up each label by one index, which goes past the end of the
;; labels where a row has several.
(define (one-label-metric? name)
  (regexp-match? #rx"^(ams@|cox-nloglik$)" name))

;; In these, and in "mphe", it takes the numbers of the predictions in turn, one for each
;; label, and does not check that there are as many: a label gets an output of another row.
(define (unchecked-metric? name)
  (or (one-label-metric? name) (equal? name "mphe")))

;; This comes right before each scoring: a callback, objective or metric may change the
;; labels of a set and the metrics. The labels are counted last, as a callback for the log
;; may run when the configuration is read.
(define (check-scored-labels s b dm)
  (match-define (cons outputs metrics) (booster-scoring b #:who (subject-who s)))
  (define labels (matrix-labels-per-row dm))
  (when (and labels (> (max labels outputs) 1))
    (check-labels-fit s labels outputs)
    (define metric (findf (if (= labels 1) unchecked-metric? one-label-metric?) metrics))
    (cond
      [(not metric) (void)]
      [(= labels 1)
       (refuse s
               (format "has 1 label for each row, the model ~a, and the metric ~a mixes them up"
                       (counted outputs "output" "outputs")
                       metric))]
      [else
       (refuse s
               (format "has ~a labels for each row, and the metric ~a takes one" labels metric))])))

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
