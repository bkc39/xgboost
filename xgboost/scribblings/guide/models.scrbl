#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     ffi/vector
                     (only-in polars head select)
                     racket/base
                     racket/list
                     threading
                     "../../main.rkt"
                     "../../plot.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag '("models" "ex-booster-lifecycle")]{Models}

This chapter saves a model of the @racket['diabetes] table, which @secref["choosing"]
describes, and looks into it:

@examples[#:eval ev #:label #f
(require datasets/core ffi/vector racket/list threading xgboost)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define model (train patients #:rounds 20 #:max-depth 2))
]

@section[#:tag '("saving" "Saving_and_loading_models")]{Saving and loading}

@racket[save-model] writes the trees, the names of the features, and the attributes. The
format goes by the name of the file, @filepath{.json} or @filepath{.ubj}, which is a binary
form of JSON:

@examples[#:eval ev #:label #f
(save-model model "diabetes.ubj")
(define loaded (load-model "diabetes.ubj"))
(equal? (predict loaded patients) (predict model patients))
]

@racket[booster->model-bytes] and @racket[model-bytes->booster] do it without a file:

@examples[#:eval ev #:label #f
(define kept (booster->model-bytes model))
(equal? (predict (model-bytes->booster kept) patients) (predict model patients))
(~> (booster->model-bytes model #:format "json")
    bytes->string/utf-8
    (substring 0 20))
]

@section[#:tag '("snapshots" "Full-state_snapshots")]{Snapshots}

A model file has no parameters for training. A @deftech{snapshot} has them too, so its
booster trains on as the first one would, unless the training draws random samples, as with
@tt{subsample}:

@examples[#:eval ev #:label #f
(define snapshot (booster->bytes model))
(define restored (bytes->booster snapshot))

(for ([round (in-range 20 25)])
  (booster-update-one-iter! model round patients)
  (booster-update-one-iter! restored round patients))
(equal? (predict restored patients) (predict model patients))
]

Keep a model file for later versions of XGBoost, and a snapshot only to go on with the
same version.

@section[#:tag "attributes"]{Attributes}

An attribute is a string that is saved with the model under a name. Early stopping, the
categories of columns and the classes of a classifier use some of their own:

@examples[#:eval ev #:label #f
(booster-set-attr! model "trained-on" "diabetes")
(booster-attr model "trained-on")
(booster-attr-names model)
]

@section[#:tag "slices"]{Slices}

@racket[booster-slice] copies some of the rounds into a new model:

@examples[#:eval ev #:label #f
(define first-ten (booster-slice model 0 10))
(map booster-boosted-rounds (list model first-ten))
]

@section[#:tag '("inspection" "Dumping_trees")]{Trees}

@racket[booster-dump] gives a string for each tree, as text, JSON, or the @racket["dot"]
language of Graphviz, which draws it:

@examples[#:eval ev #:label #f
(display (first (booster-dump model)))
(display (first (booster-dump model #:format "dot")))
]

@racket[trees->dataframe] makes one table of all trees, a Polars @tech{DataFrame} with a row for
each node:

@examples[#:eval ev #:label #f
(require (only-in polars head select))

(~> (trees->dataframe model)
    (select "ID" "Feature" "Split" "Yes" "No" "Missing" "Gain")
    (head 7))
]

A patient whose value is less than @tt{Split} goes to the node @tt{Yes}, others to @tt{No}, and
one without a value to @tt{Missing}. The @tt{Gain} of a @racket["Leaf"] is its value.

The features of a model trained on plain rows are @tt{f0}, @tt{f1} and so on.
@racket[booster-set-feature-names!] gives the model names. The @racket[#:feature-names] and
@racket[#:feature-types] of @racket[booster-dump], given together, are for that one dump.

@section[#:tag "tree-picture"]{A picture of a tree}

@racket[plot-tree] draws a tree without Graphviz. This model tells from the class, age and sex of
the people on the Titanic who survived:

@examples[#:eval ev #:label #f
(require xgboost/plot)

(define survival
  (xgb-classifier-fit (load-dataset-table 'titanic) "survived"
                      #:categorical #t
                      #:sample-weight "frequency"
                      #:n-estimators 10
                      #:max-depth 3))
(plot-tree survival)
]

People for whom the condition in a box is true take the branch @tt{yes}. The value of a leaf is
added to the log-odds of the second class, @racket["Yes"].

This is the next tree, with the gain and cover of its nodes, and drawn to the right, which is
easier to read for trees deeper than three:

@examples[#:eval ev #:label #f
(plot-tree survival #:tree-idx 1 #:with-stats? #t #:rankdir "LR")
]

@section[#:tag '("importances" "Feature_importance")]{Feature importance}

@racket[booster-feature-score] tells how much each feature is used. @racket["weight"], the
default, is the number of splits on it, and @racket["gain"] their mean gain:

@examples[#:eval ev #:label #f
(define gains (booster-feature-score model #:importance-type "gain"))
(~> (map cons (hash-ref gains 'features) (f32vector->list (hash-ref gains 'scores)))
    (sort > #:key cdr)
    (take 3))
]

A feature without a split is not in the list. @racket[plot-importance] draws these scores:

@examples[#:eval ev #:label #f
(plot-importance model #:importance-type "gain")
]

With @racket[#:out-file "gain.png"] it also writes the picture to a file.

A fit has the mean gain of every feature, divided by the sum of these, in the order of the
features:

@examples[#:eval ev #:label #f
(define fit
  (xgb-regressor-fit (load-dataset-table 'diabetes) "response"
                     #:n-estimators 20
                     #:max-depth 2))
(xgb-regressor-result-feature-importances fit)
]

@section[#:tag '("model-state" "Other_inspection")]{Configuration}

@racket[booster-config] is XGBoost's own account of the parameters of a booster, as JSON.
@racket[booster-set-config!] gives them to another one, such as a booster from a model file:

@examples[#:eval ev #:label #f
(define copy (model-bytes->booster (booster->model-bytes model)))
(booster-set-config! copy (booster-config model))
(equal? (booster-config copy) (booster-config model))
]

@(close-xgboost-eval ev)
