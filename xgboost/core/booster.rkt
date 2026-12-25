#lang racket/base

;; High-level Booster inspection: shape queries, lifecycle (slice / reset),
;; attributes, the training's scores, feature names/types, JSON config, model
;; dumps, and feature importance scores.

(require (only-in ffi/unsafe void/reference-sink)
         (only-in json string->jsexpr)
         (only-in racket/match match)
         (only-in racket/math infinite? nan?)
         (only-in threading ~>)
         (prefix-in foreign:
                    (except-in "../foreign.rkt" booster-boosted-rounds booster-save-json-config))
         (prefix-in foreign: (only-in "../foreign/booster/core.rkt" booster-boosted-rounds))
         (only-in "../foreign/booster/inspect.rkt" string->score)
         (prefix-in foreign: (only-in "../foreign/booster/persist.rkt" booster-save-json-config))
         (only-in "../foreign/structs.rkt" booster-impl-history))

(provide booster-num-feature
         booster-boosted-rounds
         booster-reset!
         booster-slice
         booster-set-attr!
         booster-attr
         booster-attr-names
         booster-delete-attr!
         booster-eval-history
         booster-best-iteration
         booster-best-score
         booster-set-best!
         booster-kind
         booster-outputs
         multi-output-trees?
         score->string
         booster-set-feature-names!
         booster-set-feature-types!
         booster-feature-names
         booster-feature-types
         booster-config
         booster-set-config!
         booster-dump
         booster-feature-score)

(define (booster-num-feature b)
  (foreign:booster-num-feature b))

(define (booster-boosted-rounds b #:who [who 'booster-boosted-rounds])
  (foreign:booster-boosted-rounds b #:who who))

(define (booster-reset! b)
  (foreign:booster-reset! b))

;; In XGBoost's slice, a tree of several outputs reads its size from the tree it
;; was copied from, which `b` may free. A snapshot has trees of its own.
(define (booster-slice b begin-layer end-layer [step 1])
  (define slice (foreign:booster-slice b begin-layer end-layer step))
  (cond
    [(multi-output-trees? slice #:who 'booster-slice)
     (define copy (foreign:booster-create))
     (foreign:booster-unserialize-from-bytes! copy (foreign:booster-serialize-to-bytes slice))
     (void/reference-sink b)
     copy]
    [else slice]))

(define (booster-set-attr! b key value)
  (foreign:booster-set-attr! b key value))

(define (booster-attr b key)
  (foreign:booster-get-attr b key))

(define (booster-attr-names b)
  (foreign:booster-get-attr-names b))

(define (booster-delete-attr! b key)
  (foreign:booster-delete-attr! b key))

(define booster-eval-history booster-impl-history)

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

(define (string->round text)
  (and (regexp-match? #rx"^[0-9]+$" text) (string->number text)))

(define (booster-best-iteration b #:who [who 'booster-best-iteration])
  (attribute-value who b best-iteration-key string->round "a round's number"))

(define (booster-best-score b)
  (attribute-value 'booster-best-score b best-score-key string->score "a number"))

(define (booster-set-best! b round score)
  (booster-set-attr! b best-iteration-key (number->string round))
  (booster-set-attr! b best-score-key (score->string score number->string)))

;; NaN and the infinities as Python and C++ print them.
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

(define (learner-config b who)
  (~> b (booster-config #:who who) string->jsexpr (hash-ref 'learner)))

(define (booster-kind b #:who who)
  (~> b (learner-config who) (hash-ref 'gradient_booster) (hash-ref 'name)))

(define (config-outputs config)
  (define parameters (hash-ref config 'learner_model_param))
  (for/fold ([outputs 1]) ([key (in-list '(num_class num_target))])
    (max outputs (string->number (hash-ref parameters key)))))

(define (booster-outputs b #:who who)
  (config-outputs (learner-config b who)))

;; XGBoost saves a model without its multi_strategy, so the trees are counted: a
;; round has one for each output, times those of its forest, unless a tree gives
;; every output.
(define (multi-output-trees? b #:who who)
  (define config (learner-config b who))
  (define booster (hash-ref config 'gradient_booster))
  (match (hash-ref booster 'gbtree booster)
    [(hash* ['gbtree_model_param (hash* ['num_trees trees] ['num_parallel_tree forest])])
     (define rounds (booster-boosted-rounds b #:who who))
     (< (string->number trees) (* rounds (config-outputs config) (string->number forest)))]
    [_ #f]))

(define (booster-set-config! b cfg)
  (foreign:booster-load-json-config! b cfg))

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
                               #:config [config #f])
  (foreign:booster-feature-score b
                                 #:importance-type importance-type
                                 #:feature-names names
                                 #:config config))
