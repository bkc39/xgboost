#lang racket/base

;; Data that XGBoost takes and cannot train on, or score.

(require (only-in ffi/vector u32vector-length u32vector-ref)
         (only-in racket/flonum flsingle)
         (only-in racket/match match match-define)
         (only-in "../foreign.rkt" dmatrix-get-feature-info dmatrix-get-uint-info dmatrix-rows)
         (only-in "../foreign/booster/bins.rkt"
                  known-bins?
                  missing-edge
                  share-cuts!
                  split-in-bin)
         (only-in "../foreign/dmatrix/metadata.rkt" dmatrix-float-info-length dmatrix-label-length)
         (only-in "../foreign/structs.rkt" quantile-dmatrix-impl-max-bin quantile-dmatrix?)
         (only-in "booster.rkt"
                  booster-objective
                  booster-outputs
                  booster-traits
                  gblinear?
                  param-value->string
                  traits
                  trees)
         (only-in "input.rkt" counted refuse subject-who))

(provide check-evaluation-bins
         check-known-bins
         check-label-width
         check-labels
         check-quantile-use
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
  (match-define (traits outputs metrics _trees) (booster-traits b #:who (subject-who s)))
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

(define hist-updaters '("grow_quantile_histmaker" "grow_gpu_hist"))

(define default-sparse-threshold (flsingle 0.2))

(define (updaters->tree-method updaters)
  (match updaters
    [(cons "grow_colmaker" _) "exact"]
    [(or '("grow_histmaker") '("grow_gpu_approx")) "approx"]
    [_ #f]))

(define (check-updaters who updaters)
  (define growing (remove* '("prune") updaters))
  (unless (and (pair? growing)
               (for/and ([updater (in-list growing)]) (member updater hist-updaters)))
    (define tree-method (updaters->tree-method updaters))
    (raise-arguments-error who
                           "a quantile DMatrix can train only with the tree method \"hist\""
                           (if tree-method "tree method" "updaters")
                           (or tree-method updaters))))

(define (check-trains-on-bins who b dtrain)
  (match (booster-traits b #:who who)
    [(traits _ _ (trees updaters max-bin sparse-threshold))
     (check-updaters who updaters)
     (define bins (quantile-dmatrix-impl-max-bin dtrain))
     (unless (= max-bin bins)
       (raise-arguments-error who
                              (string-append "the bins of the data are not those of the parameter "
                                             "max_bin; make both the same")
                              "max_bin" max-bin
                              "#:max-bin of the data" bins))
     (unless (= (flsingle sparse-threshold) default-sparse-threshold)
       (raise-arguments-error who
                              "sparse_threshold cannot change with a quantile DMatrix"
                              "sparse_threshold" sparse-threshold))]
    [_
     (raise-arguments-error who
                            "the booster gblinear cannot train with a quantile DMatrix"
                            "DMatrix" dtrain)]))

;; Refuses what XGBoost cannot train on bins. own-bins?: whether the bins were made for the
;; parameters of `b`; to compare them reads its configuration.
(define (check-quantile-use who b dtrain #:own-bins? [own-bins? #f])
  (when (quantile-dmatrix? dtrain)
    (unless own-bins?
      (check-trains-on-bins who b dtrain))
    (check-splits who b dtrain '(0 . 0) '())))

(define split-inside-bin
  (string-append "a split of the model is inside a bin of the quantile DMatrix, which would give "
                 "some rows a wrong score; use a dmatrix of this data, or make its bins with "
                 "#:ref, the quantile DMatrix that trained the model, if there is one"))

(define split-by-categories
  (string-append "the model splits a feature by categories, and the quantile DMatrix has bins of "
                 "numbers for it, which may mix categories; use a dmatrix of this data, or give "
                 "the feature the type \"c\""))

(define missing-edge-of-training
  (string-append "a round could split the training data at an edge that the bins of the evaluation "
                 "set do not have, which could give some of its rows a wrong score; make the set "
                 "with #:ref, the training DMatrix, or with dmatrix"))

(define (feature-name-or-index dm feature)
  (define names (dmatrix-get-feature-info dm "feature_name"))
  (if (pair? names) (list-ref names feature) feature))

;; For before the first round: the check of a later one would lose the rounds before it.
(define (check-evaluation-bins who name dtrain dm)
  (share-cuts! dtrain dm)
  (match (and (positive? (dmatrix-rows dm)) (missing-edge dtrain dm))
    [#f (void)]
    [(cons feature edge)
     (raise-arguments-error who missing-edge-of-training
                            "evaluation set" name
                            "feature" (feature-name-or-index dm feature)
                            "edge" edge)]))

;; fields: what else the error shows.
(define (check-splits who b dm rounds fields)
  (match (and (positive? (dmatrix-rows dm)) (split-in-bin who b dm #:rounds rounds))
    [#f (void)]
    [(cons feature split)
     (define problem
       (append (list "feature" (feature-name-or-index dm feature))
               (if (eq? split 'categories) '() (list "split" split))))
     (apply raise-arguments-error who
            (if (eq? split 'categories) split-by-categories split-inside-bin)
            (append fields problem))]))

;; Refuses a quantile DMatrix that the rounds of `b` would score wrongly.
(define (check-known-bins who b dm #:rounds [rounds '(0 . 0)] . fields)
  (when (and (quantile-dmatrix? dm) (positive? (dmatrix-rows dm)) (not (known-bins? b dm)))
    (when (gblinear? b #:who who)
      (apply raise-arguments-error who
             "the booster gblinear cannot score a quantile DMatrix; use a dmatrix of this data"
             fields))
    (check-splits who b dm rounds fields)))
