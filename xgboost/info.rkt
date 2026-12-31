#lang info

#|review: ignore|#

(define collection "xgboost")
(define version "0.5")
(define native-version "0.5")
(define native-abi-versions '((1 "0.2") (2 "0.3") (3 "0.4") (4 "0.5")))
(define deps
  `(("base" #:version "9.0")
    ("datasets-core" #:version "0.4")
    "draw-lib"
    "net-lib"
    "pict-lib"
    "plot-lib"
    ("polars" #:version "0.5")
    "scribble-lib"
    "threading-lib"
    ;; One entry for a package: `raco pkg update --all-platforms` fails on two.
    ("xgboost-x86_64-linux" #:platform #rx"^x86_64-linux(-natipkg)?$" #:version ,native-version)
    ("xgboost-aarch64-linux" #:platform #rx"^aarch64-linux(-natipkg)?$" #:version ,native-version)
    ("xgboost-aarch64-macosx" #:platform #rx"^aarch64-(macosx|darwin)$" #:version ,native-version)))
(define build-deps
  '("at-exp-lib"
    "pict-doc"
    "plot-doc"
    "plot-gui-lib"
    "racket-doc"
    "rackunit-lib"
    "sandbox-lib"
    "threading-doc"))
(define scribblings '(("scribblings/xgboost.scrbl" (multi-page))))
(define pkg-desc "Racket bindings for XGBoost")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
(define pkg-tags '("machine-learning" "statistics" "data-science" "regression" "classification"))
(define pre-install-collection "private/install-xgboost-native.rkt")

(define test-omit-paths
  '("scribblings" "tests/gpu-estimators-test.rkt" #rx"/examples/[0-9][^/]*[.]rkt$"))

(define test-timeouts
  '(("tests/bad-input-test.rkt" 300)
    ("tests/callback-test.rkt" 300)
    ("tests/categorical-cv-test.rkt" 300)
    ("tests/categorical-error-test.rkt" 300)
    ("tests/categorical-options-test.rkt" 300)
    ("tests/categorical-test.rkt" 300)
    ("tests/categorical-training-test.rkt" 300)
    ("tests/changed-results-test.rkt" 300)
    ("tests/changes-test.rkt" 300)
    ("tests/continue-test.rkt" 300)
    ("tests/core-test.rkt" 300)
    ("tests/cuda-choice-test.rkt" 300)
    ("tests/cuda-driver-test.rkt" 300)
    ("tests/cuda-test.rkt" 300)
    ("tests/cv-error-test.rkt" 300)
    ("tests/cv-test.rkt" 300)
    ("tests/docs-tags-test.rkt" 300)
    ("tests/estimator-bins-test.rkt" 300)
    ("tests/estimator-error-test.rkt" 300)
    ("tests/estimator-labels-test.rkt" 300)
    ("tests/estimator-model-test.rkt" 300)
    ("tests/estimator-python-test.rkt" 300)
    ("tests/estimator-test.rkt" 300)
    ("tests/failed-calls-test.rkt" 300)
    ("tests/feature-names-test.rkt" 300)
    ("tests/first-score-test.rkt" 300)
    ("tests/folds-test.rkt" 300)
    ("tests/foreign-booster-test.rkt" 300)
    ("tests/foreign-collection-test.rkt" 300)
    ("tests/foreign-dmatrix-test.rkt" 300)
    ("tests/foreign-prediction-test.rkt" 300)
    ("tests/foreign-safety-test.rkt" 300)
    ("tests/forest-test.rkt" 300)
    ("tests/given-gradients-test.rkt" 300)
    ("tests/gpu-estimators-test.rkt" 300)
    ("tests/guide-test.rkt" 300)
    ("tests/input-error-test.rkt" 300)
    ("tests/input-test.rkt" 300)
    ("tests/kept-categories-test.rkt" 300)
    ("tests/kept-outputs-test.rkt" 300)
    ("tests/kept-predictions-test.rkt" 300)
    ("tests/kept-rankings-test.rkt" 300)
    ("tests/keyword-test.rkt" 300)
    ("tests/label-rows-test.rkt" 300)
    ("tests/learning-rate-test.rkt" 300)
    ("tests/linear-model-test.rkt" 300)
    ("tests/many-matrices-test.rkt" 300)
    ("tests/metric-fn-test.rkt" 300)
    ("tests/multi-output-training-test.rkt" 300)
    ("tests/native-test.rkt" 300)
    ("tests/new-objectives-test.rkt" 300)
    ("tests/output-width-test.rkt" 300)
    ("tests/parallel-threads-test.rkt" 300)
    ("tests/peak-memory-test.rkt" 300)
    ("tests/plot-history-test.rkt" 300)
    ("tests/plot-image-test.rkt" 300)
    ("tests/plot-importance-test.rkt" 300)
    ("tests/plot-layout-test.rkt" 300)
    ("tests/plot-load-test.rkt" 300)
    ("tests/plot-text-test.rkt" 300)
    ("tests/plot-tree-test.rkt" 300)
    ("tests/prediction-error-test.rkt" 300)
    ("tests/prediction-shape-test.rkt" 300)
    ("tests/python-test.rkt" 300)
    ("tests/quantile-bins-test.rkt" 300)
    ("tests/quantile-error-test.rkt" 300)
    ("tests/quantile-test.rkt" 300)
    ("tests/query-weights-test.rkt" 300)
    ("tests/ranker-test.rkt" 300)
    ("tests/renewed-rankings-test.rkt" 300)
    ("tests/ruinous-params-test.rkt" 300)
    ("tests/saved-models-test.rkt" 300)
    ("tests/scored-labels-test.rkt" 300)
    ("tests/sparse-input-test.rkt" 300)
    ("tests/text-labels-test.rkt" 300)
    ("tests/time-limits-test.rkt" 300)
    ("tests/training-error-test.rkt" 300)
    ("tests/training-test.rkt" 300)
    ("tests/trees-dataframe-test.rkt" 300)
    ("tests/update-test.rkt" 300)
    ("private/lifetime-test.rkt" 300)))
