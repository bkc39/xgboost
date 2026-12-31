#lang racket/base

;; Links to these places in the manual are on other pages, so each must keep its tag.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require (for-syntax racket/base)
           "../private/test-runtime.rkt" ;; noqa
           (only-in racket/class new send)
           (only-in racket/file make-temporary-directory)
           (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           (only-in racket/runtime-path define-runtime-module-path-index)
           rackunit
           (only-in scribble/base-render render%)
           (only-in scribble/core collect-info-ht)
           (only-in scribble/html-render render-mixin))

  (define-runtime-module-path-index manual "../scribblings/xgboost.scrbl")

  (define sections
    '("A_ranker_from_a_table" "Booster_Attributes_and_Configuration" "Booster_Snapshots"
      "Categorical_splits" "Choosing_what_to_predict" "Constructors" "Contents" "DART_booster"
      "DMatrix_Metadata" "Data" "Declaring_query_groups" "Demo_Helpers" "Differences_from_Python"
      "Dumping_trees" "Evaluation" "Evaluation_sets" "Example" "Feature_importance"
      "Feature_interaction_constraints" "Feature_names" "Fits" "Full-state_snapshots"
      "In-place_prediction" "Inspecting_a_DMatrix" "Installation" "Keyword_conveniences"
      "Loading_from_a_file" "Model_IO" "Monotonic_constraints" "Other_inspection"
      "Predicting_and_scoring" "Prediction" "Predictions" "Process-global_configuration"
      "Process_Configuration" "Random_forests" "Results" "Saving_and_loading_models"
      "Sparse_and_columnar_inputs" "Stepping_a_custom_objective_by_hand" "The_CUDA_Build"
      "The___objective-fn_keyword" "The___params_bundle" "Training" "Training_a_ranker"
      "Updating_a_booster_s_parameters" "Version" "Version_and_build_information" "XGBoost"
      "callbacks" "changed-errors-0.4" "changed-models-0.4" "changed-packages-0.4"
      "changed-training-0.4" "changes-since-0.3" "changes-since-0.4" "config" "continuing"
      "cross-validation" "data" "early-stopping"
      "ex-aft-survival" "ex-booster-attrs" "ex-booster-dumps" "ex-booster-lifecycle"
      "ex-booster-snapshot" "ex-callbacks" "ex-categorical" "ex-classifier" "ex-cross-validation"
      "ex-cuda-classification" "ex-cuda-regression" "ex-custom-objective"
      "ex-dmatrix-constructors" "ex-dmatrix-metadata" "ex-dmatrix-slicing-binary" "ex-get-started"
      "ex-global-apis" "ex-inplace-columnar" "ex-inplace-csr" "ex-inplace-dense" "ex-iris"
      "ex-iris-polars" "ex-learning-to-rank" "ex-param-recipes" "ex-poisson-bikes"
      "ex-print-dmatrix" "ex-quantile-cuts" "ex-quantile-regression" "ex-random-forest"
      "ex-ranker" "ex-regressor" "ex-robust-regression" "ex-root-api" "ex-save-load"
      "ex-train-classifier" "ex-train-multiclass" "ex-train-regression" "ex-train-with-eval"
      "examples" "getting-started" "gpu-training" "guide-categories" "guide-input"
      "guide-row-values" "inspection" "metric-functions" "objectives" "own-loop" "parameters"
      "prediction" "ranking" "recipes" "reference" "reference-boosters" "reference-callbacks"
      "reference-categories" "reference-cv" "reference-data" "reference-dmatrix"
      "reference-estimators" "reference-estimators-save" "reference-feature-names"
      "reference-foreign" "reference-input" "reference-plots" "reference-polars"
      "reference-prediction" "reference-process" "reference-quantile" "reference-saving"
      "reference-training" "training" "tree-picture" "user-guide"))

  (define terms
    '("dataframe" "dmatrix" "literate program" "query group" "right censored" "snapshot"))

  (define doc (dynamic-require manual 'doc))

  (define tags
    (parameterize ([current-error-port (open-output-nowhere)])
      (define directory (make-temporary-directory))
      (define renderer (new (render-mixin render%) [dest-dir directory]))
      (define pages (list "index.html"))
      (define traversed (send renderer traverse (list doc) pages))
      (define collected (send renderer collect (list doc) pages traversed))
      (delete-directory directory)
      (collect-info-ht collected)))

  (for ([section (in-list sections)])
    (check-true (hash-has-key? tags `(part ,section)) section))
  (for ([term (in-list terms)])
    (check-true (hash-has-key? tags `(tech ,term)) term))
  (define (title-and-number tag)
    (match-define (vector title _ number _ _) (hash-ref tags `(part ,tag)))
    (list title number))
  (check-equal? (title-and-number "ex-booster-lifecycle") (title-and-number "models")))
