#lang racket/base

;; High-level Booster inspection: shape queries, lifecycle (slice / reset),
;; parameters, attributes, the best round, feature names/types, JSON config,
;; model dumps, and feature importance scores.

(require (only-in json read-json string->jsexpr)
         (only-in racket/dict in-dict)
         (only-in racket/match match match-define)
         (only-in racket/math infinite? nan?)
         (only-in racket/string string-join string-replace)
         (only-in threading ~>)
         (prefix-in foreign:
                    (except-in "../foreign.rkt"
                               booster-boosted-rounds
                               booster-feature-score
                               booster-load-json-config!
                               booster-num-feature
                               booster-save-json-config
                               booster-set-param!
                               booster-set-params!))
         (prefix-in foreign:
                    (only-in "../foreign/booster/core.rkt"
                             booster-boosted-rounds
                             booster-num-feature
                             booster-set-param!
                             booster-set-params!))
         (prefix-in foreign: (only-in "../foreign/booster/derived.rkt" booster-config-derived))
         (only-in "../foreign/booster/inspect.rkt" string->score)
         (prefix-in foreign: (only-in "../foreign/booster/inspect.rkt" booster-feature-score))
         (only-in "../foreign/booster/output-widths.rkt" config-outputs)
         (prefix-in foreign:
                    (only-in "../foreign/booster/output-widths.rkt" booster-save-json-config))
         (prefix-in foreign: (only-in "../foreign/booster/persist.rkt" booster-load-json-config!))
         (only-in "../foreign/booster/ruinous-params.rkt" ruinous-params)
         (only-in "../foreign/structs.rkt" set-booster-impl-best-round!))

(provide (struct-out debiasing)
         (struct-out ideal)
         (struct-out traits)
         (struct-out trees)
         booster-num-feature
         booster-boosted-rounds
         booster-reset!
         booster-slice
         booster-set-param!
         booster-set-params!
         booster-set-attr!
         booster-attr
         booster-attr-names
         booster-delete-attr!
         booster-best-iteration
         booster-best-score
         booster-set-best!
         booster-kind
         booster-objective
         booster-outputs
         booster-traits
         booster-tree-count
         estimates-first-score?
         gblinear?
         multi-output-trees?
         params-ideal
         param-key->string
         param-value->string
         params->pairs
         predicts-in-place?
         read-attribute
         score->string
         booster-set-feature-names!
         booster-set-feature-types!
         booster-feature-names
         booster-feature-types
         booster-config
         booster-set-config!
         booster-dump
         booster-feature-score)

(define (booster-num-feature b #:who [who 'booster-num-feature])
  (foreign:booster-num-feature b #:who who))

(define (booster-boosted-rounds b #:who [who 'booster-boosted-rounds])
  (foreign:booster-boosted-rounds b #:who who))

(define (booster-reset! b)
  (foreign:booster-reset! b))

(define (booster-slice b begin-layer end-layer [step 1])
  (foreign:booster-slice b begin-layer end-layer step))

(define (param-key->string k)
  (cond
    [(string? k) k]
    [(symbol? k) (string-replace (symbol->string k) "-" "_")]
    [(keyword? k) (string-replace (keyword->string k) "-" "_")]
    [else (format "~a" k)]))

(define (params->pairs params)
  (cond
    [(not params) '()]
    [(hash? params) (hash->list params)]
    [else params]))

(define (param-value->string v)
  (cond
    [(string? v) v]
    [(symbol? v) (symbol->string v)]
    [(keyword? v) (keyword->string v)]
    [(boolean? v) (if v "true" "false")]
    [(int64? v) (number->string v)]
    [(real? v) (real->param-string (real->double-flonum v))]
    [(and (list? v) (andmap real? v))
     (string-join (map param-value->string v) "," #:before-first "(" #:after-last ")")]
    [else (format "~a" v)]))

;; XGBoost misreads the digits of a larger one, but not a float.
(define (int64? v)
  (and (exact-integer? v) (<= (- (expt 2 63)) v (sub1 (expt 2 63)))))

;; XGBoost reads some parameters as JSON, where these are its names for what JSON does not
;; have, and takes "-inf" for a number.
(define (real->param-string x)
  (cond
    [(nan? x) "NaN"]
    [(infinite? x) (if (positive? x) "Infinity" "-Infinity")]
    [else (number->string x)]))

(define (booster-set-param! b key value #:who [who 'booster-set-param!])
  (foreign:booster-set-param! b
                              (param-key->string key)
                              (param-value->string value)
                              #:who who))

;; `params` is a dictionary, which may have a key twice.
(define (booster-set-params! b params #:who [who 'booster-set-params!])
  (foreign:booster-set-params! b
                               (for/list ([(key value) (in-dict params)])
                                 (cons (param-key->string key) (param-value->string value)))
                               #:who who))

(define (booster-set-attr! b key value)
  (foreign:booster-set-attr! b key value))

(define (booster-attr b key)
  (foreign:booster-get-attr b key))

(define (booster-attr-names b)
  (foreign:booster-get-attr-names b))

(define (booster-delete-attr! b key)
  (foreign:booster-delete-attr! b key))

;; The best round and its score are attributes, spelled as Python's, so that
;; either language reads them from a saved model.
(define best-iteration-key "best_iteration")
(define best-score-key "best_score")

(define (attribute-value who b key convert expected)
  (define text (booster-attr b key))
  (and text
       (or (convert text)
           (raise-arguments-error who
                                  (string-append "the model's attribute " key " is not " expected)
                                  "value" text))))

;; The JSON of an attribute, or an end-of-file object, which is no JSON, where the text
;; is not one value. A text cut inside an escape gives an error that is no exn:fail:read.
(define (read-attribute text)
  (define in (open-input-string text))
  (with-handlers ([exn:fail? (lambda (_e) eof)])
    (define value (read-json in))
    (if (eof-object? (read-json in)) value eof)))

(define (string->round text)
  (and (regexp-match? #rx"^[0-9]+$" text) (string->number text)))

(define (booster-best-iteration b #:who [who 'booster-best-iteration])
  (attribute-value who b best-iteration-key string->round "a round's number"))

(define (booster-best-score b)
  (attribute-value 'booster-best-score b best-score-key string->score "a number"))

(define (booster-set-best! b round score)
  (set-booster-impl-best-round! b round)
  (booster-set-attr! b best-iteration-key (number->string round))
  (booster-set-attr! b best-score-key (score->string score number->string)))

(define (score->string score finite->string)
  (cond
    [(nan? score) "nan"]
    [(infinite? score) (if (positive? score) "inf" "-inf")]
    [else (finite->string score)]))

(define (booster-set-feature-names! b names)
  (foreign:booster-set-feature-info! b "feature_name" names))

(define (booster-set-feature-types! b types)
  (foreign:booster-set-feature-info! b "feature_type" types))

(define (booster-feature-names b)
  (foreign:booster-get-feature-info b "feature_name"))

(define (booster-feature-types b)
  (foreign:booster-get-feature-info b "feature_type"))

(define (booster-config b #:who [who 'booster-config])
  (foreign:booster-save-json-config b #:who who))

(define (learner config)
  (~> config string->jsexpr (hash-ref 'learner)))

(define (gradient-booster config)
  (hash-ref (learner config) 'gradient_booster))

;; "gbtree", which "dart" is too, or "gblinear".
(define (booster-kind b #:who who)
  (~> b (booster-config #:who who) gradient-booster (hash-ref 'name)))

(define (gblinear? b #:who who)
  (equal? (booster-kind b #:who who) "gblinear"))

;; Python predicts with the others from a DMatrix; for a model on a GPU, after a warning.
(define (predicts-in-place? b #:who who)
  (match-define (hash* ['gradient_booster (hash* ['name kind])]
                       ['generic_param (hash* ['device device])])
    (~> b (booster-config #:who who) learner))
  (and (equal? device "cpu") (not (equal? kind "gblinear"))))

(define (config-objective config)
  (~> config learner (hash-ref 'objective) (hash-ref 'name)))

(define (booster-objective b #:who who)
  (config-objective (booster-config b #:who who)))

(define (booster-outputs b #:who who)
  (config-outputs (booster-config b #:who who)))

;; Whether the first score of a model comes from the gradient of its objective.
(define (estimates-first-score? b #:who who)
  (match-define (hash* ['objective (hash* ['name objective])]
                       ['learner_train_param (hash* ['boost_from_average average])])
    (~> b (booster-config #:who who) learner))
  (not (or (equal? average "0") (member objective '("survival:aft" "survival:cox")))))

;; What XGBoost names the metric of an objective, but for a number after "@".
(define default-metrics
  (hash "binary:hinge" "error"
        "binary:logistic" "logloss"
        "binary:logitraw" "logloss"
        "count:poisson" "poisson-nloglik"
        "multi:softmax" "mlogloss"
        "multi:softprob" "mlogloss"
        "rank:map" "map"
        "rank:ndcg" "ndcg"
        "rank:pairwise" "ndcg"
        "reg:absoluteerror" "mae"
        "reg:expectileerror" "expectile"
        "reg:gamma" "gamma-deviance"
        "reg:logistic" "rmse"
        "reg:normal" "normal-nloglik"
        "reg:pseudohubererror" "mphe"
        "reg:quantileerror" "quantile"
        "reg:squarederror" "rmse"
        "reg:squaredlog1perror" "rmsle"
        "reg:squaredlogerror" "rmsle"
        "reg:tweedie" "tweedie-nloglik"
        "survival:aft" "aft-nloglik"
        "survival:cox" "cox-nloglik"))

;; XGBoost adds the default metric to the configuration when it first scores, and gives it the
;; ranking parameters of the objective.
(define (config-metrics config)
  (match-define (hash* ['metrics metrics]
                       ['objective (and objective (hash* ['name name]))]
                       ['learner_train_param (hash* ['disable_default_eval_metric disabled])])
    (learner config))
  (define default
    (and (null? metrics) (equal? disabled "0") (hash-ref default-metrics name #f)))
  (if default (list (hash-set objective 'name default)) metrics))

(define (config-ranking config)
  (hash-ref (hash-ref (learner config) 'objective) 'lambdarank_param #f))

;; The number of places of a query that count, given ranking parameters, or #f for all.
(define (top-places params)
  (match params
    [(hash* ['lambdarank_pair_method "topk"] ['lambdarank_num_pair_per_sample pairs])
     (if (equal? pairs unset-pairs) 32 (string->number pairs))]
    [_ #f]))

(define unset-pairs (number->string (sub1 (expt 2 32))))

;; What "ndcg" takes of the best order of a query, given ranking parameters. gain: "1", or "0"
;; where a label is its own gain. places: the `top-places`.
(struct ideal (gain places) #:transparent)

(define (params-ideal params)
  (ideal (hash-ref params 'ndcg_exp_gain) (top-places params)))

(define (ndcg-ideals metrics)
  (for/list ([metric (in-list metrics)]
             #:when (regexp-match? #rx"^ndcg" (hash-ref metric 'name)))
    (~> metric (hash-ref 'lambdarank_param) params-ideal)))

;; What each round depends on: the name of the objective, the number of outputs, the names of
;; the metrics that score a DMatrix, a `trees`, or #f for gblinear, a `debiasing`, or #f, the
;; `ruinous-params`, the ranking parameters of the objective, or #f, and the `ndcg-ideals`.
(struct traits (objective outputs metrics trees debiasing ruinous ranking ideals))

;; With lambdarank_unbiased, an objective learns how much the place of a row in its query
;; counts. topk: the number of places, or #f if that depends on the queries.
(struct debiasing (topk))

(define (config-debiasing config)
  (match (hash-ref (learner config) 'objective)
    [(hash* ['lambdarank_param (and params (hash* ['lambdarank_unbiased "1"]))])
     (debiasing (top-places params))]
    [_ #f]))

;; The updaters that grow the trees, by name, and what they do with the values.
(struct trees (updaters max-bin sparse-threshold))

(define (config-trees config)
  (define booster (gradient-booster config))
  (match (hash-ref booster 'gbtree booster)
    [(hash* ['updater (list (hash* ['name updaters]) ...)]
            ['tree_train_param (hash* ['max_bin max-bin] ['sparse_threshold threshold])])
     (trees updaters (string->number max-bin) (string->number threshold))]
    [_ #f]))

;; The configuration is read once until it changes; the first round may change the outputs.
(define (booster-traits b #:who who)
  (define (derive)
    (define config (booster-config b #:who who))
    (define metrics (config-metrics config))
    (traits (config-objective config)
            (config-outputs config)
            (map (lambda (metric) (hash-ref metric 'name)) metrics)
            (config-trees config)
            (config-debiasing config)
            (ruinous-params (learner config))
            (config-ranking config)
            (ndcg-ideals metrics)))
  (define (rounds?)
    (positive? (booster-boosted-rounds b #:who who)))
  (foreign:booster-config-derived b derive #:rounds? rounds?))

;; XGBoost saves a model without its multi_strategy, so the trees are counted: a round has one
;; for each output, times those of its forest, unless a tree gives every output, or the outputs
;; were fewer.  Only the trees tell these two apart.
(define (multi-output-trees? b #:who who)
  (define config (booster-config b #:who who))
  (define-values (total forest) (config-tree-counts config))
  (define rounds (booster-boosted-rounds b #:who who))
  (and (< total (* rounds (config-outputs config) forest))
       (regexp-match? #rx#"\"size_leaf_vector\":\"([2-9]|1[0-9])"
                      (foreign:booster-save-model-to-bytes b #:format "json"))))

;; -> how many trees there are, and in a forest. A linear model has none.
(define (config-tree-counts config)
  (define booster (gradient-booster config))
  (match (hash-ref booster 'gbtree booster)
    [(hash* ['gbtree_model_param (hash* ['num_trees total] ['num_parallel_tree forest])])
     (values (string->number total) (string->number forest))]
    [_ (values 0 0)]))

(define (booster-tree-count b #:who who)
  (define-values (total _forest) (config-tree-counts (booster-config b #:who who)))
  total)

(define (booster-set-config! b cfg)
  (foreign:booster-load-json-config! b cfg #:who 'booster-set-config!))

(define (booster-dump b
                     #:format [fmt "text"]
                     #:with-stats? [stats? #f]
                     #:feature-names [names #f]
                     #:feature-types [types #f])
  (cond
    [(or names types)
     (unless (and names types)
       (error 'booster-dump
              "#:feature-names and #:feature-types must be provided together"))
     (foreign:booster-dump-model-with-features b names types
                                               #:format fmt
                                               #:with-stats? stats?)]
    [else
     (foreign:booster-dump-model b
                                 #:format fmt
                                 #:with-stats? stats?)]))

(define (booster-feature-score b
                               #:importance-type [importance-type "weight"]
                               #:feature-names [names #f]
                               #:config [config #f]
                               #:who [who 'booster-feature-score])
  (foreign:booster-feature-score b
                                 #:importance-type importance-type
                                 #:feature-names names
                                 #:config config
                                 #:who who))
