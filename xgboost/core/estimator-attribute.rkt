#lang racket/base

;; What a fit knows and XGBoost does not is saved with its model, in an attribute:
;; {"classes":{"type":"string","values":["no","yes"]},"kind":"classifier",
;;  "missing":"+nan.0","version":1}

(require (only-in json jsexpr->string)
         (only-in racket/match match)
         (only-in racket/math nan?)
         (only-in "booster.rkt" booster-attr booster-set-attr! read-attribute)
         (only-in "classes.rkt" classes-kind classes? labels->classes)
         (only-in "input.rkt" missing->flonum))

(provide (struct-out estimator)
         booster-estimator
         check-raw-data
         estimator-attribute
         refuse-damaged
         set-estimator!)

;; kind: 'regressor, 'ranker or 'classifier; missing: a flonum; classes: a list, or #f
;; for the first two.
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

(define (read-classes value)
  (define classes
    (match value
      [(hash* ['type "symbol"] ['values (list (? string? names) ...)]) (map string->symbol names)]
      [(hash* ['type type] ['values (? classes? classes)])
       #:when (equal? type (symbol->string (classes-kind classes)))
       classes]
      [_ #f]))
  (and (classes? classes) (labels->classes classes)))

(define (kind-fits? kind fields classes)
  (match kind
    ["classifier" (and classes #t)]
    [(or "regressor" "ranker") (not (hash-has-key? fields 'classes))]
    [_ #f]))

;; As `number->string` writes a flonum. The reader would obey a "#e", which makes the exact
;; number of a large exponent for hours.
(define (read-marker text)
  (define marker
    (and (regexp-match? #px"^[+-]?(?:nan[.]0|inf[.]0|[0-9]+(?:[.][0-9]+)?(?:e[+-]?[0-9]+)?)$" text)
         (string->number text 10 'number-or-false 'decimal-as-inexact)))
  (and (flonum? marker) marker))

(define (parse-estimator fields)
  (match fields
    [(hash* ['version 1] ['kind (? string? kind)] ['missing (? string? marker)])
     (define missing (read-marker marker))
     (define classes (read-classes (hash-ref fields 'classes #f)))
     (and missing
          (kind-fits? kind fields classes)
          (estimator (string->symbol kind) missing classes))]
    [_ #f]))

(define (refuse-damaged who b)
  (raise-arguments-error who
                         "the model's estimator attribute is damaged"
                         "attribute" (booster-attr b estimator-attribute)))

(define (booster-estimator who b)
  (define text (booster-attr b estimator-attribute))
  (and text
       (or (parse-estimator (read-attribute text))
           (refuse-damaged who b))))

(define (same-marker? a b)
  (define x (missing->flonum a))
  (define y (missing->flonum b))
  (or (= x y) (and (nan? x) (nan? y))))

;; Whether training can continue the model of a fit with raw data. That has no queries. What a
;; fit has as missing is also missing where it predicts, so there cannot be another marker.
(define (check-raw-data who b missing)
  (define own (booster-estimator who b))
  (when (and own (eq? (estimator-kind own) 'ranker))
    (raise-arguments-error
     who
     (string-append "#:from is the model of a ranker, and raw data has no queries; "
                    "give a DMatrix that has them, as (dmatrix X #:labels y #:group sizes)")
     "attribute" estimator-attribute))
  (unless (or (not own) (same-marker? (estimator-missing own) missing))
    (raise-arguments-error
     who
     (string-append "#:missing is not the missing marker of the fit that #:from is the model of; "
                    "give that one, or first remove the attribute from the model with "
                    "booster-delete-attr!")
     "#:missing" missing
     "marker of the fit" (estimator-missing own)
     "attribute" estimator-attribute)))
