#lang info

#|review: ignore|#

(define collection "xgboost")
(define version "0.1")
(define deps '(("base" #:version "9.0") "net-lib" "scribble-lib" "polars"))
(define build-deps '("rackunit-lib" "racket-doc"))
(define scribblings '(("scribblings/xgboost.scrbl" (multi-page))))
(define pkg-desc "Racket bindings for XGBoost")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
(define pkg-tags '("machine-learning" "statistics" "data-science" "regression" "classification"))
(define pre-install-collection "private/install-xgboost-native.rkt")

(define test-timeouts
  '(("tests/core-test.rkt" 300)
    ("tests/foreign-booster-test.rkt" 300)
    ("tests/foreign-dmatrix-test.rkt" 300)
    ("private/lifetime-test.rkt" 300)))
