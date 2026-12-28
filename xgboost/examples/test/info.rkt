#lang info

;; raco review lints this as a normal module and flags every `info`
;; definition as unused; #lang info has no value-level uses to detect.
#|review: ignore|#

;; Test harnesses for the literate `examples/*.rkt` programs.  Each `NN-name.rkt`
;; here requires its `#lang scribble/lp2` sibling `../NN-name.rkt` (which exports
;; a `run-example` thunk), drives it from `(module+ main ...)`, and checks it from
;; `(module+ test ...)`.  Run the whole suite with `raco test xgboost/examples/test/`.

;; The CUDA harnesses (24, 25) self-skip on CPU-only builds, but reaching that
;; decision calls `cuda-available?`, which makes the native XGBoost write
;; "XGBoost is not compiled with CUDA support" to stderr on a CPU build.  Under
;; `raco test --drdr` (used by pkg-build.racket-lang.org) any stderr write counts
;; as a failure, and this one comes from native fd 2 so it can't be captured
;; Racket-side.  They do nothing useful without a GPU, so omit them from
;; `raco test`; run them on a GPU explicitly with
;; `racket xgboost/examples/test/24-cuda-regression.rkt`.
(define test-omit-paths
  '("24-cuda-regression.rkt"
    "25-cuda-classification.rkt"))

;; The native-backed demos can be slow on a loaded/`--drdr` builder; give them the
;; same generous per-test headroom as the package integration tests.
(define test-timeouts
  '(("00-print-dmatrix.rkt" 300)
    ("01-train-regression.rkt" 300)
    ("02-train-classifier.rkt" 300)
    ("04-train-multiclass.rkt" 300)
    ("05-train-with-eval.rkt" 300)
    ("06-iris.rkt" 300)
    ("27-get-started.rkt" 300)
    ("30-iris-polars.rkt" 300)
    ("31-callbacks.rkt" 300)
    ("32-cross-validation.rkt" 300)
    ("33-categorical.rkt" 300)
    ("34-classifier.rkt" 300)
    ("35-regressor.rkt" 300)
    ("36-ranker.rkt" 300)
    ("37-random-forest.rkt" 300)
    ("07-robust-regression.rkt" 300)
    ("08-quantile-regression.rkt" 300)
    ("09-poisson-bikes.rkt" 300)
    ("10-aft-survival.rkt" 300)
    ("23-custom-objective.rkt" 300)
    ("03-save-load.rkt" 300)
    ("26-booster-snapshot.rkt" 300)
    ("12-dmatrix-constructors.rkt" 300)
    ("14-dmatrix-metadata.rkt" 300)
    ("15-dmatrix-slicing-binary.rkt" 300)
    ("16-quantile-cuts.rkt" 300)
    ("13-high-level-root-api.rkt" 300)
    ("17-booster-lifecycle-config.rkt" 300)
    ("18-booster-attrs.rkt" 300)
    ("19-booster-dumps-feature-scores.rkt" 300)
    ("20-inplace-predict-dense.rkt" 300)
    ("21-inplace-predict-csr.rkt" 300)
    ("22-inplace-predict-columnar.rkt" 300)
    ("28-param-recipes.rkt" 300)
    ("29-learning-to-rank.rkt" 300)
    ("11-global-apis.rkt" 300)
    ("24-cuda-regression.rkt" 300)
    ("25-cuda-classification.rkt" 300)))
