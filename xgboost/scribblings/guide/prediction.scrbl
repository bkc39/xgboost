#lang scribble/manual

@(require (for-label ffi/vector
                     racket/base
                     racket/contract
                     "../../main.rkt"))

@title[#:tag "prediction"]{Prediction}

@racket[predict] runs a trained booster over a DMatrix, or any data that
@racket[dmatrix] accepts. The result is a list with one entry per row:

@racketblock[
(require xgboost)

(predict model dtrain)
(predict model '((1.0 2.0 0.5)))
]

An entry is a number, or a list of numbers where a row has several. For a
@racket["binary:logistic"] model it is the probability of class 1, for
@racket["multi:softmax"] the class, and for @racket["multi:softprob"] the list of
the probabilities of each class.

For large results, @racket[#:as 'f32vector] gives the same numbers in one
@racket[f32vector?], row by row, and @racket[#:as 'predictions] adds their shape,
as NumPy has it. For 150 flowers and three classes that is @racket['(150 3)], and the
vector has 450 numbers:

@racketblock[
(define flowers (predict iris-model X #:as 'predictions))
(predictions-shape flowers)
(predictions-vector flowers)
]

@section{Feature names}

A model trained on a table or DataFrame knows its features by name. Data with names
must have the same ones in the same order, or @racket[predict] raises an error that
lists them. @racket[#:columns] selects and orders the columns:

@racketblock[
(predict priced new-houses #:columns (booster-feature-names priced))
]

Rows without names are accepted if they have the right number of features, and the model
has no categories. @racket[#:validate-features? #f] skips these checks, but not that of
the number.

The text of a categorical column is read by the model's categories. One that the model
has not seen is an error, or missing with @racket[#:unseen-category 'missing]: see
@secref["guide-categories"].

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

@racket[#:iteration-range] selects the boosting rounds that predict, as a pair of the
first and the one after the last. An end of @racket[0] is the last round, so the
default, @racket['(0 . 0)], means all of them, also after early stopping;
@racket['best] means those up to the best round:

@racketblock[
(predict model dtest #:iteration-range '(0 . 50))
(predict model dtest #:iteration-range 'best)
]

@racket[#:base-margin] starts from the raw score of another model, instead of the
model's base score:

@racketblock[
(define start (predict first-model X #:output 'margin))
(predict second-model X #:base-margin start)
]

@section{In-place prediction}

For serving, you often have a single batch of raw features and no reason to
build a DMatrix first. The @racket[inplace-predict],
@racket[inplace-predict-csr], and @racket[inplace-predict-columns] variants
predict directly from Racket data, with the @racket[#:iteration-range],
@racket[#:base-margin] and @racket[#:as] of @racket[predict] and an
@racket[#:output] of @racket['value] or @racket['margin]:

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
