#lang racket/base

;; High-level Booster inspection: shape queries, lifecycle (slice / reset),
;; parameters, attributes, the best round, feature names/types, JSON config,
;; model dumps, and feature importance scores.

(require (only-in racket/match match-define)
         (only-in racket/math infinite? nan?)
         (only-in racket/string string-replace)
         (prefix-in foreign: "../foreign.rkt")
         (only-in "../foreign/booster/inspect.rkt" string->score))

(provide booster-num-feature
         booster-boosted-rounds
         booster-reset!
         booster-slice
         booster-set-param!
         booster-set-attr!
         booster-attr
         booster-attr-names
         booster-delete-attr!
         booster-best-iteration
         booster-best-score
         booster-set-best!
         booster-kind
         gblinear?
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

(define (booster-boosted-rounds b)
  (foreign:booster-boosted-rounds b))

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

(define (param-value->string v)
  (cond
    [(string? v) v]
    [(symbol? v) (symbol->string v)]
    [(keyword? v) (keyword->string v)]
    [(boolean? v) (if v "true" "false")]
    [(exact-integer? v) (number->string v)]
    [(real? v) (number->string (real->double-flonum v))]
    [else (format "~a" v)]))

(define (booster-set-param! b key value)
  (foreign:booster-set-param! b
                              (param-key->string key)
                              (param-value->string value)))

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

(define (string->round text)
  (and (regexp-match? #rx"^[0-9]+$" text) (string->number text)))

(define (booster-best-iteration b)
  (attribute-value 'booster-best-iteration b best-iteration-key string->round "a round's number"))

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

(define (booster-config b)
  (foreign:booster-save-json-config b))

;; "gbtree", "dart" or "gblinear". XGBoost escapes the quotes in a string of its
;; config, so only the parameter itself matches.
(define (booster-kind b)
  (match-define (list _ kind) (regexp-match #rx"\"booster\":\"([a-z]+)\"" (booster-config b)))
  kind)

(define (gblinear? b)
  (equal? (booster-kind b) "gblinear"))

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
