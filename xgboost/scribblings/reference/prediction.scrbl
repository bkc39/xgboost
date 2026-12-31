#lang scribble/manual

@(require "common.rkt")

@title[#:tag '("reference-prediction" "Prediction")]{Prediction}

@defproc[(predict [booster booster?]
                  [X (or/c dmatrix? data/c)]
                  [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                  [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                  [#:missing missing real? +nan.0]
                  [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                  [#:validate-features? validate-features? any/c #t]
                  [#:base-margin base-margin base-margin/c #f]
                  [#:output output (or/c 'value 'margin 'contribs
                                          'approx-contribs 'interactions 'leaf)
                            'value]
                  [#:iteration-range iteration-range
                                     (or/c (cons/c exact-nonnegative-integer?
                                                   exact-nonnegative-integer?)
                                           'best)
                                     '(0 . 0)]
                  [#:as as (or/c 'list 'f32vector 'predictions) 'list])
         (or/c list? f32vector? predictions?)]{
Predicts for each row of @racket[X], a DMatrix or anything @racket[dmatrix]
accepts. @racket[ncol], @racket[columns], @racket[missing] and
@racket[unseen-category] are as in @racket[dmatrix], and an error for a DMatrix. A table
or DataFrame is read by the model's categories.

@racket[X] must have the model's feature names in the model's order, if both have
names, and its categories. @racket[columns] selects the features;
@racket[#:validate-features? #f] skips the check, and takes codes as they are. See
@secref["reference-feature-names"] and @secref["reference-categories"].

@racketblock[
(predict model df #:columns (booster-feature-names model))]

The result has one entry per row: a flonum, or a list where a row has several, such
as the probabilities of a @racket["multi:softprob"] model. @racket[#:as 'f32vector]
gives the numbers in one flat vector, row by row, and @racket[#:as 'predictions] adds
their shape.

@racketblock[
(predict model X)
(predictions-shape (predict model X #:as 'predictions #:output 'contribs))]

The shape is that of the array Python returns, for @math{n} rows, @math{F}
features, @math{T} trees and @math{K} outputs, which are the classes, labels, quantiles or
expectiles of the model, or the mean and the logarithm of the variance:

@tabular[#:style 'boxed #:column-properties '(left left left) #:row-properties '(bottom-border ())
(list
 (list @elem{@racket[output]} "One output" @elem{@math{K} outputs})
 (list @elem{@racket['value]} @math{(n)} @elem{@math{(n K)}; @racket["multi:softmax"]: @math{(n)}, the class})
 (list @elem{@racket['margin]} @math{(n)} @math{(n K)})
 (list @elem{@racket['contribs], @racket['approx-contribs]} @math{(n F+1)} @math{(n K F+1)})
 (list @racket['interactions] @math{(n F+1 F+1)} @math{(n K F+1 F+1)})
 (list @elem{@racket['leaf]} @elem{@math{(n T)}, or @math{(n)} for one tree} @math{(n T)}))]

A @racket["reg:quantileerror"] model sorts the quantiles of a row in @racket['value]. In
@racket['margin] they are in the order of @tt{quantile_alpha}, and may cross.

@racket['approx-contribs] is an error for a model with trees of several outputs, those of
@racket["multi_output_tree"]. A @racket["gblinear"] model has contributions,
but no interactions or leaves.

Data without rows gives @racket['()], of shape @racket['(0)]. Contributions and
interactions need a DMatrix with all of the model's features. A model that has had no round
does not predict.

@racket[iteration-range] is a pair of the first round and the one after the last;
an end of @racket[0] is the last round, and @racket['best] stands for the rounds up
to @racket[booster-best-iteration], for a model trained with early stopping. A range
past the last round is an error, and so is one without rounds, for which Python returns
the base score. Contributions, interactions and leaves begin at round 0: for later
rounds, use @racket[booster-slice]. A @racket["gblinear"] model has only its last round,
so any range but all of its rounds is an error; Python uses the last round instead.

@racketblock[
(predict model X #:iteration-range '(10 . 20))
(predict model X #:iteration-range 'best)]

@racket[base-margin] is the raw score to start from, instead of the model's base
score. It has a number for each row and output, as the @racket['margin] prediction of a
model with as many outputs has. A column that it names is not a feature. A DMatrix has
its own.
}

@defstruct*[predictions ([vector f32vector?] [shape (listof exact-nonnegative-integer?)])
            #:transparent]{
The result of a prediction with @racket[#:as 'predictions]: the numbers in
row-major order, and their shape, which is that of the array Python returns.}

@defproc[(inplace-predict [booster booster?]
                          [X data/c]
                          [#:ncol ncol (or/c #f exact-positive-integer?) #f]
                          [#:columns columns (or/c #f (listof (or/c string? symbol?))) #f]
                          [#:missing missing real? +nan.0]
                          [#:unseen-category unseen-category (or/c 'error 'missing) 'error]
                          [#:validate-features? validate-features? any/c #t]
                          [#:base-margin base-margin base-margin/c #f]
                          [#:output output (or/c 'value 'margin) 'value]
                          [#:iteration-range iteration-range
                                             (or/c (cons/c exact-nonnegative-integer?
                                                           exact-nonnegative-integer?)
                                                   'best)
                                             '(0 . 0)]
                          [#:as as (or/c 'list 'f32vector 'predictions) 'list])
         (or/c list? f32vector? predictions?)]{
As @racket[predict], without building a DMatrix; only values and margins. A
@racket["gblinear"] model does not predict in place.
}

@deftogether[(@defproc[(inplace-predict-csr [booster booster?]
                                            [indptr u64vector?]
                                            [indices u32vector?]
                                            [values f32vector?]
                                            [ncol exact-positive-integer?]
                                            [#:missing missing real? +nan.0]
                                            [#:validate-features? validate-features? any/c #t]
                                            [#:base-margin base-margin base-margin/c #f]
                                            [#:output output (or/c 'value 'margin) 'value]
                                            [#:iteration-range iteration-range
                                                               (or/c (cons/c exact-nonnegative-integer?
                                                                             exact-nonnegative-integer?)
                                                                     'best)
                                                               '(0 . 0)]
                                            [#:as as (or/c 'list 'f32vector 'predictions) 'list])
                       (or/c list? f32vector? predictions?)]
              @defproc[(inplace-predict-columns [booster booster?]
                                                [columns (non-empty-listof f32vector?)]
                                                [#:missing missing real? +nan.0]
                                                [#:validate-features? validate-features? any/c #t]
                                                [#:base-margin base-margin base-margin/c #f]
                                                [#:output output (or/c 'value 'margin) 'value]
                                                [#:iteration-range iteration-range
                                                                   (or/c (cons/c exact-nonnegative-integer?
                                                                                 exact-nonnegative-integer?)
                                                                         'best)
                                                                   '(0 . 0)]
                                                [#:as as (or/c 'list 'f32vector 'predictions) 'list])
                       (or/c list? f32vector? predictions?)])]{
As @racket[inplace-predict], for the data of @racket[csr->dmatrix] or
@racket[columns->dmatrix]. Such data has no names, and codes for its categories, which
a model that has the categories takes only with @racket[#:validate-features? #f].
}
