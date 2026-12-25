#lang racket/base

;; Feature names, categories and widths: what a model takes from its data, and what it asks
;; of the data it is given later, as Python's.

(require (only-in racket/dict in-dict)
         (only-in racket/match match match-define)
         (prefix-in foreign: "../foreign.rkt")
         (only-in "categories.rkt"
                  coding
                  coding-categories
                  matrix-coding
                  model-coding
                  set-categories!
                  types->codes)
         (only-in "input.rkt" refuse subject-who))

(provide adopt-features!
         check-categories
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

;; The categories of a DMatrix must be the model's, in their order. As in Python,
;; the model may know a feature as categorical, and the DMatrix as a number.
(define (check-categories s features b dm)
  (match-define (coding codes categories) features)
  (match-define (coding own-codes own-categories) (matrix-coding dm))
  (define (refuse-feature j problem . fields)
    (define names (or (matrix-names dm) (model-names b)))
    (apply refuse s problem "feature" (if names (list-ref names j) j) fields))
  (define (own j)
    (match (assv j own-categories)
      [(cons _ categories) categories]
      [#f #f]))
  (for ([j (in-list own-codes)]
        #:unless (memv j codes))
    (refuse-feature j "has a categorical feature where the model has numbers"
                    "categories" (own j)))
  (for ([(j expected) (in-dict categories)]
        #:when (< j (foreign:dmatrix-cols dm))
        #:unless (equal? expected (own j)))
    (refuse-feature j
                    (string-append "does not have the model's categories; "
                                   "make it with #:categorical (booster-categories model)")
                    "expected" expected
                    "given" (own j)))
  (for ([(j given) (in-dict own-categories)]
        #:unless (assv j categories))
    (refuse-feature j "has categories where the model was trained on codes, without categories"
                    "given" given)))

;; A model takes the names, types and categories of the first data it sees that has
;; any rows. One with rounds that does not know its types was trained on numbers.
(define (adopt-features! s b dm)
  (unless (zero? (foreign:dmatrix-rows dm))
    (define names (matrix-names dm))
    (define expected (model-names b))
    (define types (foreign:dmatrix-get-feature-info dm "feature_type"))
    (define adopts-types?
      (and (pair? types)
           (null? (foreign:booster-get-feature-info b "feature_type"))
           (or (null? (types->codes types)) (zero? (foreign:booster-boosted-rounds b)))))
    (cond
      [expected (check-names s expected names)]
      [names (foreign:booster-set-feature-info! b "feature_name" names)]
      [else (void)])
    (when adopts-types?
      (foreign:booster-set-feature-info! b "feature_type" types)
      (define categories (coding-categories (matrix-coding dm)))
      (when (pair? categories)
        (set-categories! b categories)))
    (unless adopts-types?
      (check-categories s (model-coding (subject-who s) b) b dm))))
