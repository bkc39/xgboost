#lang racket/base

;; What a fit knows and XGBoost does not is saved with its model, in an attribute:
;; {"classes":{"type":"string","values":["no","yes"]},"kind":"classifier",
;;  "missing":"+nan.0","version":1}

(require (only-in json jsexpr->string)
         (only-in racket/match match)
         (only-in "booster.rkt" booster-attr booster-set-attr! read-attribute)
         (only-in "classes.rkt" classes-kind classes? labels->classes))

(provide (struct-out estimator)
         booster-estimator
         estimator-attribute
         refuse-damaged
         set-estimator!)

;; kind: 'regressor or 'classifier; missing: a flonum; classes: a list, or #f for a
;; regressor.
(struct estimator (kind missing classes))

(define estimator-attribute "xgboost-rkt:estimator")

(define (classes->jsexpr classes)
  (define kind (classes-kind classes))
  (hasheq 'type (symbol->string kind)
          'values (if (eq? kind 'symbol) (map symbol->string classes) classes)))

(define (set-estimator! b own)
  (define fields
    (hasheq 'version 1
            'kind (symbol->string (estimator-kind own))
            'missing (number->string (estimator-missing own))))
  (define classes (estimator-classes own))
  (booster-set-attr! b
                     estimator-attribute
                     (jsexpr->string (if classes
                                         (hash-set fields 'classes (classes->jsexpr classes))
                                         fields)
                                     #:encode 'all)))

(define (read-flonum text)
  (string->number text 10 'number-or-false 'decimal-as-inexact))

(define (read-classes value)
  (define classes
    (match value
      [(hash* ['type "symbol"] ['values (list (? string? names) ...)]) (map string->symbol names)]
      [(hash* ['type type] ['values (? classes? classes)])
       #:when (equal? type (symbol->string (classes-kind classes)))
       classes]
      [_ #f]))
  (and (classes? classes) (labels->classes classes)))

(define (parse-estimator fields)
  (match fields
    [(hash* ['version 1]
            ['kind (? string? (app string->symbol kind))]
            ['missing (? string? (app read-flonum (? flonum? missing)))])
     (define classes (read-classes (hash-ref fields 'classes #f)))
     (and (or classes (not (eq? kind 'classifier)))
          (estimator kind missing classes))]
    [_ #f]))

(define (refuse-damaged who b)
  (raise-arguments-error who
                         "the model's estimator attribute is damaged"
                         "attribute" (booster-attr b estimator-attribute)))

;; -> an `estimator`, or #f for a model that no fit made.
(define (booster-estimator who b)
  (define text (booster-attr b estimator-attribute))
  (and text
       (or (parse-estimator (read-attribute text))
           (refuse-damaged who b))))
