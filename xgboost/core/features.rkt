#lang racket/base

;; Feature names and widths: what a model takes from its data, and what it asks
;; of the data it is given later, as Python's.

(require (prefix-in foreign: "../foreign.rkt")
         (only-in "input.rkt" refuse))

(provide adopt-features!
         check-names
         check-width
         matrix-names
         model-names)

(define (names-or-false names)
  (and (pair? names) names))

(define (matrix-names dm)
  (names-or-false (foreign:dmatrix-get-feature-info dm "feature_name")))

(define (model-names b)
  (names-or-false (foreign:booster-get-feature-info b "feature_name")))

(define (check-names s expected given)
  (define (differing field names others)
    (define left (remove* others names))
    (if (null? left) '() (list field left)))
  (cond
    [(or (not expected) (equal? expected given)) (void)]
    [(not given)
     (refuse s "does not have the model's feature names" "expected" expected "given" #f)]
    [else
     (apply refuse s "does not have the model's feature names" "expected" expected "given" given
            (append (differing "missing" expected given)
                    (differing "unexpected" given expected)))]))

(define (check-width s features columns #:narrower? [narrower? #f])
  (unless (if narrower? (<= columns features) (= columns features))
    (refuse s "does not have the model's number of features"
            "features" features
            "columns" columns)))

;; A model takes the names and types of the first data it sees that has any rows.
(define (adopt-features! s b dm)
  (unless (zero? (foreign:dmatrix-rows dm))
    (define names (matrix-names dm))
    (define expected (model-names b))
    (define (adopt! field)
      (define info (foreign:dmatrix-get-feature-info dm field))
      (when (and (pair? info) (null? (foreign:booster-get-feature-info b field)))
        (foreign:booster-set-feature-info! b field info)))
    (unless expected
      (adopt! "feature_name"))
    (adopt! "feature_type")
    (check-names s expected names)))
