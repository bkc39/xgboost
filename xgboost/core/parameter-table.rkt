#lang racket/base

;; Tables of hyperparameters. The table of an estimator gives its functions their keywords
;; and contracts, and says what a value is called in XGBoost.
;;
;; The values are an immutable `hasheq` with every key of the table, and the other
;; parameters of #:params as symbols with "-".

(require (for-syntax racket/base)
         (only-in racket/contract/base contract-name flat-contract-predicate or/c)
         (only-in racket/dict dict-ref in-dict)
         (only-in racket/format ~a)
         (only-in racket/list first group-by)
         (only-in racket/match match-define match-lambda)
         (only-in racket/string string-replace)
         syntax/parse/define
         (only-in "booster.rkt" param-key->string params->pairs)
         (only-in "input-contracts.rkt" params-problem))

(provide (for-syntax table-of-parameters)
         define-estimator-parameters
         define-parameters
         define-with-parameters
         hyperparameter/c
         hyperparameters->params
         hyperparameters-problem)

;; name: what XGBoost calls it, or #f if it is not sent. optional?: whether it may be #f,
;; which leaves the default to XGBoost.
(struct parameter (key default contract optional? name aliases))

;; refused: pairs of a key and a sentence.
(struct parameter-table (parameters refused))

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

;; The parameters that are sent to XGBoost, by their names there.
(define (hyperparameters->params table hyperparameters)
  (define own
    (for*/list ([row (in-list (parameter-table-parameters table))]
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
  (or (params-problem params)
      (entries-problem table
                       (for/list ([(spelling value) (in-dict (params->pairs params))])
                         (list (spelling->key table spelling) spelling value)))))

(define (entries-problem table entries)
  (define (refusal entry)
    (dict-ref (parameter-table-refused table) (first entry) #f))
  (define repetition
    (match-lambda
      [(list* (list key first-spelling _) (list _ second-spelling _) _)
       (~a key " is there twice, as " first-spelling " and " second-spelling)]
      [_ #f]))
  (define (violation entry)
    (match-define (list key _ value) entry)
    (value-problem table key value))
  (or (ormap refusal entries)
      (ormap repetition (group-by first entries))
      (ormap violation entries)))

(begin-for-syntax
  (struct estimator-table (value keys)
    #:property prop:procedure
    (lambda (self stx)
      (syntax-parse stx
        [_:id (estimator-table-value self)])))

  (define ((renamed convert) key)
    (datum->syntax key (convert (symbol->string (syntax-e key))) key))

  ;; argument: an identifier spelled as the keyword, which `->i` puts into its messages.
  (define-syntax-class table-of-parameters
    #:attributes ([key 1] [keyword 1] [argument 1])
    (pattern (~var table (static estimator-table? "a table of hyperparameters"))
      #:with (key ...) (estimator-table-keys (attribute table.value))
      #:with (keyword ...) (map (renamed string->keyword) (attribute key))
      #:with (argument ...)
      (map (renamed (lambda (name) (string->symbol (string-append "#:" name)))) (attribute key)))))

(define-syntax-parse-rule (define-parameters [key:id default:expr contract:expr
                                                     (~or* #f name:id) (alias:id ...)] ...)
  (begin
    (define key
      (parameter 'key default contract (not default) (~? 'name #f) '(alias ...)))
    ...))

(define-syntax-parse-rule (define-estimator-parameters table:id (row:id ...) ;; noqa
                            #:refused ([refused-key:id sentence:expr] ...))
  (begin
    (define value (parameter-table (list row ...) (list (cons 'refused-key sentence) ...)))
    (define-syntax table (estimator-table #'value #'(row ...)))))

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
