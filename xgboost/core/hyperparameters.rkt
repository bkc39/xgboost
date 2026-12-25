#lang racket/base

;; The hyperparameters of the estimators. The table of an estimator gives its functions
;; their keywords and contracts, and says what a value is called in XGBoost.
;;
;; The values are an immutable `hasheq` with every key of the table, and the other
;; parameters of #:params as symbols with "-".

(require (for-syntax racket/base)
         (only-in racket/contract/base
                  >=/c
                  between/c
                  contract-name
                  flat-contract-predicate
                  flat-named-contract
                  integer-in
                  or/c)
         (only-in racket/dict dict-ref in-dict)
         (only-in racket/format ~a ~s)
         (only-in racket/list group-by)
         (only-in racket/match match match-define)
         (only-in racket/string string-prefix? string-replace)
         syntax/parse/define
         (only-in "booster.rkt" param-key->string params->pairs)
         (only-in "input-contracts.rkt" explained params-problem)
         (only-in "input.rkt" column-name->string column-name?))

(provide (for-syntax parameter-table)
         classifier-parameters
         define-with-parameters
         hyperparameters->params
         hyperparameters-problem
         hyperparameter/c
         ranking-objective?
         regressor-parameters)

;; name: what XGBoost calls it, or #f if it is not sent. optional?: whether it may be #f,
;; which leaves the default to XGBoost.
(struct parameter (key default contract optional? name aliases))

;; refused: pairs of a key and a sentence.
(struct table (parameters refused))

(define-syntax-parse-rule (define-parameters [key:id default:expr contract:expr
                                                     (~or* #f name:id) (alias:id ...)] ...)
  (begin
    (define key
      (parameter 'key default contract (not default) (~? 'name #f) '(alias ...)))
    ...))

(begin-for-syntax
  (struct estimator-table (value keys)
    #:property prop:procedure
    (lambda (self stx)
      (syntax-parse stx
        [_:id (estimator-table-value self)])))

  (define ((renamed convert) key)
    (datum->syntax key (convert (symbol->string (syntax-e key))) key))

  ;; argument: an identifier spelled as the keyword, which `->i` puts into its messages.
  (define-syntax-class parameter-table
    #:attributes ([key 1] [keyword 1] [argument 1])
    (pattern (~var table (static estimator-table? "a table of hyperparameters"))
      #:with (key ...) (estimator-table-keys (attribute table.value))
      #:with (keyword ...) (map (renamed string->keyword) (attribute key))
      #:with (argument ...)
      (map (renamed (lambda (name) (string->symbol (string-append "#:" name)))) (attribute key)))))

(define-syntax-parse-rule (define-estimator-parameters name:id (key:id ...)
                            #:refused ([refused-key:id sentence:expr] ...))
  (begin
    (define value (table (list key ...) (list (cons 'refused-key sentence) ...)))
    (define-syntax name (estimator-table #'value #'(key ...)))))

(define unsupplied (string->uninterned-symbol "unsupplied"))

;; Defines a function with the keywords of `parameters` and #:params after its own formals.
(define-syntax-parse-rule (define-with-parameters parameters:parameter-table ;; noqa
                            (name:id formal ...)
                            hyperparameters:id
                            body:expr ...+)
  (define (name formal ... (~@ parameters.keyword [parameters.key unsupplied]) ... ;; noqa
                #:params [params #f])
    (define hyperparameters
      (merge-hyperparameters parameters
                             (list (cons 'parameters.key parameters.key) ...)
                             params))
    body ...))

(define (ranking-objective? objective)
  (string-prefix? (column-name->string objective) "rank:"))

(define regression-objective/c
  (explained '(and/c (or/c string? symbol?) (not/c ranking-objective?))
             (lambda (objective)
               (cond
                 [(not (column-name? objective)) "expected a string or a symbol"]
                 [(ranking-objective? objective)
                  (~a (~s objective) " is a ranking objective, which a regressor cannot train")]
                 [else #f]))))

(define (named/c name pattern)
  (flat-named-contract name
                       (lambda (v)
                         (and (column-name? v) (regexp-match? pattern (column-name->string v))))))

(define tree-method/c
  (named/c '(or/c "auto" "hist" "approx" "exact") #px"^(?:auto|hist|approx|exact)$"))

(define device/c
  (named/c '(or/c "cpu" "cuda" "cuda:N" "gpu" "gpu:N") #px"^(?:cpu|(?:cuda|gpu)(?::[0-9]+)?)$"))

(define fraction/c (between/c 0 1))
(define nonnegative/c (>=/c 0))

(define-parameters
  [n-estimators 100 exact-positive-integer? #f ()]
  [objective "reg:squarederror" regression-objective/c objective ()]
  [learning-rate #f nonnegative/c learning_rate (eta)]
  [max-depth #f exact-nonnegative-integer? max_depth ()]
  [min-child-weight #f nonnegative/c min_child_weight ()]
  [gamma #f nonnegative/c gamma (min-split-loss)]
  [subsample #f fraction/c subsample ()]
  [colsample-bytree #f fraction/c colsample_bytree ()]
  [colsample-bynode #f fraction/c colsample_bynode ()]
  [reg-alpha #f nonnegative/c reg_alpha (alpha)]
  [reg-lambda #f nonnegative/c reg_lambda (lambda)]
  [scale-pos-weight #f nonnegative/c scale_pos_weight ()]
  [tree-method #f tree-method/c tree_method ()]
  [device #f device/c device ()]
  [n-jobs #f (or/c -1 exact-nonnegative-integer?) nthread (nthread)]
  [random-state 0 (integer-in 0 2147483647) seed (seed)])

(define eval-metric-elsewhere "eval_metric is not a hyperparameter here; use #:eval-metric")
(define early-stopping-elsewhere
  "early_stopping_rounds is not a hyperparameter here; use #:early-stopping-rounds")

(define-estimator-parameters regressor-parameters
  (n-estimators objective learning-rate max-depth min-child-weight gamma subsample
                colsample-bytree colsample-bynode reg-alpha reg-lambda tree-method device n-jobs
                random-state)
  #:refused ([eval-metric eval-metric-elsewhere]
             [early-stopping-rounds early-stopping-elsewhere]
             [num-class "num_class is for a classifier; use train for this objective"]))

(define-estimator-parameters classifier-parameters
  (n-estimators learning-rate max-depth min-child-weight gamma subsample colsample-bytree
                colsample-bynode reg-alpha reg-lambda scale-pos-weight tree-method device n-jobs
                random-state)
  #:refused ([eval-metric eval-metric-elsewhere]
             [early-stopping-rounds early-stopping-elsewhere]
             [num-class "num_class follows from the classes; use train for another"]
             [objective "objective follows from the classes; use train for another"]))

(define (table-ref table key)
  (findf (lambda (row) (eq? (parameter-key row) key)) (table-parameters table)))

(define (hyperparameter/c table key)
  (match-define (parameter _ _ contract optional? _ _) (table-ref table key))
  (if optional? (or/c #f contract) contract))

(define (spelling->key table spelling)
  (define key (string->symbol (string-replace (param-key->string spelling) "_" "-")))
  (define aliased (findf (lambda (row) (memq key (parameter-aliases row))) (table-parameters table)))
  (if aliased (parameter-key aliased) key))

(define (merge-hyperparameters table keywords params)
  (define defaults
    (for/hasheq ([row (in-list (table-parameters table))])
      (values (parameter-key row) (parameter-default row))))
  (define with-params
    (for/fold ([merged defaults]) ([(spelling value) (in-dict (params->pairs params))])
      (hash-set merged (spelling->key table spelling) value)))
  (for/fold ([merged with-params])
            ([(key value) (in-dict keywords)]
             #:unless (eq? value unsupplied))
    (hash-set merged key value)))

;; The parameters that are sent to XGBoost, by their names there.
(define (hyperparameters->params table hyperparameters)
  (define own
    (for*/list ([row (in-list (table-parameters table))]
                [name (in-value (parameter-name row))]
                [value (in-value (hash-ref hyperparameters (parameter-key row)))]
                #:when (and name value))
      (cons name value)))
  (define others
    (for/list ([(key value) (in-hash hyperparameters #t)]
               #:unless (table-ref table key))
      (cons key value)))
  (append own others))

(define (value-problem table key value)
  (define row (table-ref table key))
  (cond
    [(or (not row) ((flat-contract-predicate (hyperparameter/c table key)) value)) #f]
    [else (~a key ": expected " (contract-name (parameter-contract row)))]))

;; Why `params` cannot be the #:params of the estimator, or #f.
(define (hyperparameters-problem table params)
  (define (own-problem)
    (define pairs (params->pairs params))
    (define (key-of pair)
      (spelling->key table (car pair)))
    (or (for/or ([key (in-list (map key-of pairs))])
          (dict-ref (table-refused table) key #f))
        (for/or ([same (in-list (group-by key-of pairs))])
          (match same
            [(list* (cons first-spelling _) (cons second-spelling _) _)
             (~a (key-of (car same)) " is there twice, as "
                 first-spelling " and " second-spelling)]
            [_ #f]))
        (for/or ([pair (in-list pairs)])
          (value-problem table (key-of pair) (cdr pair)))))
  (or (params-problem params) (own-problem)))
