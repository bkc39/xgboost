#lang scribble/manual

@(require (for-label ffi/vector
                     racket/base
                     racket/contract
                     "../../main.rkt"))

@title[#:tag "prediction"]{Prediction}

@racket[predict] runs a trained booster over a DMatrix, or any data that
@racket[dmatrix] accepts. By default it returns a
list of predictions; pass @racket[#:as 'f32vector] to get the raw
@racket[f32vector?] copied from XGBoost instead:

@racketblock[
(require xgboost)

(define preds (predict model dtrain))                 (code:comment "list of reals")
(define vec   (predict model dtrain #:as 'f32vector)) (code:comment "f32vector")
(predict model '((1.0 2.0 0.5)))
]

For a @racket["binary:logistic"] model the values are class-1 probabilities; for
@racket["multi:softprob"] the output has @racket[nrow]×@racket[num-class] entries
(row-major), while @racket["multi:softmax"] yields one predicted class index per
row.

@section{Feature names}

A model trained on a table or DataFrame knows its features by name. Data with names
must have the same ones in the same order, or @racket[predict] raises an error that
lists them. @racket[#:columns] selects and orders the columns:

@racketblock[
(predict priced new-houses #:columns (booster-feature-names priced))
]

Rows without names are accepted if they have the right number of features.
@racket[#:validate-features? #f] skips the check of the names.

@section{Choosing what to predict}

@racket[#:output] selects the kind of output. @racket['value] (the default) is
the final prediction; @racket['margin] is the raw score before the logistic or
softmax transform; @racket['leaf] gives per-tree leaf indices; and
@racket['contribs] / @racket['approx-contribs] /
@racket['interactions] / @racket['approx-interactions] return SHAP-style feature
attributions:

@racketblock[
(predict model dtrain #:output 'margin)
(predict model dtrain #:output 'contribs)
]

@racket[#:iteration-end] limits prediction to the first @racket[N] boosting
rounds. The default, @racket[0], means all of them, also after early stopping;
@racket['best] means those up to the best round:

@racketblock[
(predict model dtest #:iteration-end 'best)
]

@section{In-place prediction}

For serving, you often have a single batch of raw features and no reason to
build a DMatrix first. The @racket[inplace-predict],
@racket[inplace-predict-csr], and @racket[inplace-predict-columns] variants
predict directly from Racket data, with the @racket[#:iteration-end] and
@racket[#:as] of @racket[predict] and an @racket[#:output] of @racket['value] or
@racket['margin]:

@racketblock[
(code:comment "anything that dmatrix accepts")
(inplace-predict model '((1.0 2.0 0.5) (2.0 1.0 1.5)))
(inplace-predict model features #:ncol 3 #:as 'f32vector)

(code:comment "CSR triple: indptr, indices, values, ncol")
(inplace-predict-csr model indptr indices values 3)

(code:comment "one f32vector per column")
(inplace-predict-columns model
                         (list (f32vector 1.0 2.0 3.0)
                               (f32vector 2.0 1.0 0.5)
                               (f32vector 0.5 1.5 0.0)))
]

In-place prediction returns the same numbers as building a DMatrix and calling
@racket[predict]; it just skips the intermediate allocation.
