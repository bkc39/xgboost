#lang racket/base

;; The values are an immutable `hasheq` with every key of the table, and the other
;; parameters of #:params as symbols with "-".

(require (for-syntax racket/base
                     (only-in racket/syntax format-id))
         (only-in racket/contract/base
                  contract-name
                  flat-contract-predicate
                  or/c
                  the-unsupplied-arg)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a)
         (only-in racket/list group-by)
         (only-in racket/match match-define match-lambda)
         (only-in racket/string string-replace)
         syntax/parse/define
         (only-in "booster.rkt" param-key->string params->pairs)
         (only-in "input-contracts.rkt" given)
         (only-in "training-contracts.rkt" params-problem))

(provide (for-syntax table-of-parameters)
         define-derived-parameters
         define-estimator-parameters
         define-parameters
         define-params
         define-with-parameters
         hyperparameter-of
         hyperparameter/c
         hyperparameters->params
         hyperparameters-problem)

;; name: what XGBoost calls it, or #f if it is not sent. optional?: whether it may be #f,
;; which leaves the default to XGBoost.
(struct parameter (key default contract optional? name aliases))

;; refused: a hash from a key to a sentence; elsewhere: one to what takes its value instead.
(struct parameter-table (parameters refused elsewhere))

(define unsupplied (string->uninterned-symbol "unsupplied"))

(define (table-ref table key)
  (findf (lambda (row) (eq? (parameter-key row) key)) (parameter-table-parameters table)))

(define (hyperparameter/c table key)
  (match-define (parameter _ _ contract optional? _ _) (table-ref table key))
  (if optional? (or/c #f contract) contract))

(define (spelling->key table spelling)
  (define key (string->symbol (string-replace (param-key->string spelling) "_" "-")))
  (define aliased
    (findf (lambda (row) (memq key (parameter-aliases row))) (parameter-table-parameters table)))
  (if aliased (parameter-key aliased) key))

(define (change-parameters table changed)
  (for/list ([row (in-list (parameter-table-parameters table))])
    (or (findf (lambda (own) (eq? (parameter-key own) (parameter-key row))) changed)
        row)))

(define (merge-hyperparameters table keywords params)
  (define defaults
    (for/hasheq ([row (in-list (parameter-table-parameters table))])
      (values (parameter-key row) (parameter-default row))))
  (define with-params
    (for/fold ([merged defaults]) ([(spelling value) (in-dict (params->pairs params))])
      (hash-set merged (spelling->key table spelling) value)))
  (for/fold ([merged with-params])
            ([(key value) (in-dict keywords)]
             #:unless (eq? value unsupplied))
    (hash-set merged key value)))

;; The value that a fit with these arguments has for `key`, or #f.
(define (hyperparameter-of table key params [keyword-value the-unsupplied-arg])
  (define keywords
    (if (eq? keyword-value the-unsupplied-arg) '() (list (cons key keyword-value))))
  (hash-ref (merge-hyperparameters table keywords (given params)) key #f))

;; The parameters that are sent to XGBoost, by their names there.
(define (hyperparameters->params table hyperparameters)
  (define own
    (for*/list ([row (in-list (parameter-table-parameters table))]
                #:do [(match-define (parameter key _ _ _ name _) row)
                      (define value (hash-ref hyperparameters key))]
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
  (or (misplaced-problem table params)
      (params-problem params)
      (entries-problem table
                       (for/list ([(spelling value) (in-dict (params->pairs params))])
                         (list (spelling->key table spelling) spelling value)))))

;; Asked before what a value is: that of `eval_set` is no parameter's.
(define (misplaced-problem table params)
  (match-define (parameter-table _ refused elsewhere) table)
  (define refusal
    (match-lambda
      [(cons spelling _)
       (define key (spelling->key table spelling))
       (define place (hash-ref elsewhere key #f))
       (cond
         [(hash-ref refused key #f)]
         [place (~a spelling " is not a hyperparameter here; use " place)]
         [else #f])]
      [_ #f]))
  (and (or (hash? params) (list? params))
       (ormap refusal (params->pairs params))))

(define (entries-problem table entries)
  (define repetition
    (match-lambda
      [(list* (list key first-spelling _) (list _ second-spelling _) _)
       (~a key " is there twice, as " first-spelling " and " second-spelling)]
      [_ #f]))
  (define (violation entry)
    (match-define (list key _ value) entry)
    (value-problem table key value))
  (or (ormap repetition (group-by (match-lambda [(list key _ _) key]) entries))
      (ormap violation entries)))

(begin-for-syntax
  (define (key->keyword key)
    (datum->syntax key (string->keyword (symbol->string (syntax-e key))) key))

  (struct estimator-table (value keys)
    #:property prop:procedure
    (lambda (self stx)
      (syntax-parse stx
        [_:id (estimator-table-value self)])))

  ;; argument: an identifier spelled as the keyword, which `->i` puts into its messages. It
  ;; has the scopes of the table's name, so that who writes that can refer to it.
  (define-syntax-class table-of-parameters
    #:attributes ([key 1] [keyword 1] [argument 1])
    (pattern (~var table (static estimator-table? "a table of hyperparameters"))
      #:with (key ...) (estimator-table-keys (attribute table.value))
      #:with (keyword ...) (map key->keyword (attribute key))
      #:with (argument ...)
      (for/list ([key (in-list (attribute key))])
        (format-id #'table "#:~a" key #:source key)))))

(define-syntax-parse-rule (define-parameters [key:id default:expr contract:expr
                                                     (~or* #f name:id) (alias:id ...)] ...)
  (begin
    (define key
      (parameter 'key default contract (not default) (~? 'name #f) '(alias ...)))
    ...))

(define-syntax-parse-rule (define-estimator-parameters table:id (row:id ...) ;; noqa
                            #:refused ([refused-key:id sentence:expr] ...)
                            #:elsewhere elsewhere:expr)
  (begin
    (define value
      (parameter-table (list row ...) (hasheq (~@ 'refused-key sentence) ...) elsewhere))
    (define-syntax table (estimator-table #'value #'(row ...)))))

;; A table with the rows of `base`, of which some have another default, contract or name in
;; XGBoost. It refuses what `base` refuses.
(define-syntax-parse-rule (define-derived-parameters table:id base:table-of-parameters ;; noqa
                            ([row:id new-default:expr
                                     (~optional (~seq #:contract new-contract:expr))
                                     (~optional (~seq #:sent-as new-name:id))]
                             ...)
                            #:refused ([refused-key:id sentence:expr] ...)
                            #:elsewhere elsewhere-of-table:expr)
  (begin
    (define derived
      (parameter-table
       (change-parameters base
                          (list (struct-copy parameter row
                                             [default new-default]
                                             (~? [contract new-contract])
                                             (~? [name 'new-name]))
                                ...))
       (hash-set* (parameter-table-refused base) (~@ 'refused-key sentence) ...)
       elsewhere-of-table))
    (define-syntax table (estimator-table #'derived #'(base.key ...)))))

;; Defines a function with the keywords of `parameters` and #:params after its own formals.
(define-syntax-parse-rule (define-with-parameters parameters:table-of-parameters ;; noqa
                            (name:id formal ...)
                            hyperparameters:id
                            body:expr ...+)
  (define (name formal ... (~@ parameters.keyword [parameters.key unsupplied]) ... ;; noqa
                #:params [params #f])
    (define hyperparameters ;; noqa
      (merge-hyperparameters parameters
                             (list (cons 'parameters.key parameters.key) ...)
                             params))
    body ...))

;; Defines the function that gives the hash of the hyperparameters of `parameters`.
(define-syntax-parse-rule (define-params name:id parameters:table-of-parameters) ;; noqa
  (define-with-parameters parameters (name) hyperparameters ;; noqa
    hyperparameters))
