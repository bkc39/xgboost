#lang info

#|review: ignore|#

(define collection "xgboost")
(define version "0.4")
(define native-version "0.4")
(define native-abi-versions '((1 "0.2") (2 "0.3") (3 "0.4")))
(define deps
  `(("base" #:version "9.0")
    ("datasets-core" #:version "0.4")
    "net-lib"
    "polars"
    "scribble-lib"
    "threading-lib"
    ;; One entry for a package: `raco pkg update --all-platforms` fails on two.
    ("xgboost-x86_64-linux" #:platform #rx"^x86_64-linux(-natipkg)?$" #:version ,native-version)
    ("xgboost-aarch64-linux" #:platform #rx"^aarch64-linux(-natipkg)?$" #:version ,native-version)
    ("xgboost-aarch64-macosx" #:platform #rx"^aarch64-(macosx|darwin)$" #:version ,native-version)))
(define build-deps '("at-exp-lib" "racket-doc" "rackunit-lib" "sandbox-lib" "threading-doc"))
(define scribblings '(("scribblings/xgboost.scrbl" (multi-page))))
(define pkg-desc "Racket bindings for XGBoost")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
(define pkg-tags '("machine-learning" "statistics" "data-science" "regression" "classification"))
(define pre-install-collection "private/install-xgboost-native.rkt")

(define test-omit-paths
  '("scribblings" "tests/gpu-estimators-test.rkt" #rx"/examples/[0-9][^/]*[.]rkt$"))

(define test-timeouts
  '(("tests/callback-test.rkt" 300)
    ("tests/categorical-cv-test.rkt" 300)
    ("tests/categorical-error-test.rkt" 300)
    ("tests/categorical-options-test.rkt" 300)
    ("tests/categorical-test.rkt" 300)
    ("tests/categorical-training-test.rkt" 300)
    ("tests/changes-test.rkt" 300)
    ("tests/continue-test.rkt" 300)
    ("tests/core-test.rkt" 300)
    ("tests/cuda-driver-test.rkt" 300)
    ("tests/cuda-test.rkt" 300)
    ("tests/cv-error-test.rkt" 300)
    ("tests/cv-test.rkt" 300)
    ("tests/docs-tags-test.rkt" 300)
    ("tests/estimator-error-test.rkt" 300)
    ("tests/estimator-model-test.rkt" 300)
    ("tests/estimator-python-test.rkt" 300)
    ("tests/estimator-test.rkt" 300)
    ("tests/feature-names-test.rkt" 300)
    ("tests/folds-test.rkt" 300)
    ("tests/foreign-booster-test.rkt" 300)
    ("tests/foreign-collection-test.rkt" 300)
    ("tests/foreign-dmatrix-test.rkt" 300)
    ("tests/foreign-prediction-test.rkt" 300)
    ("tests/foreign-safety-test.rkt" 300)
    ("tests/forest-test.rkt" 300)
    ("tests/guide-test.rkt" 300)
    ("tests/input-error-test.rkt" 300)
    ("tests/input-test.rkt" 300)
    ("tests/kept-categories-test.rkt" 300)
    ("tests/keyword-test.rkt" 300)
    ("tests/metric-fn-test.rkt" 300)
    ("tests/native-test.rkt" 300)
    ("tests/prediction-error-test.rkt" 300)
    ("tests/prediction-shape-test.rkt" 300)
    ("tests/python-test.rkt" 300)
    ("tests/ranker-test.rkt" 300)
    ("tests/training-error-test.rkt" 300)
    ("tests/training-test.rkt" 300)
    ("private/lifetime-test.rkt" 300)))
