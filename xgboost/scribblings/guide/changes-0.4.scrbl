#lang scribble/manual

@(require (for-label racket/base
                     "../../main.rkt"
                     "../../plot.rkt"))

@title[#:tag "changes-since-0.4"]{Changes since 0.4}

XGBoost is 3.5.0 now; it was 3.0.5. Programs keep their form, but a new model has other
numbers. The notes of the releases between them have the details:
@hyperlink["https://github.com/dmlc/xgboost/releases"]{XGBoost releases}.

@section[#:tag "changed-models-0.4"]{Models}

A saved model of 0.4 loads, predicts the same and can be continued, and its categories are
kept, with two exceptions:

@itemlist[
 @item{A model with multi-output trees, those of @racket["multi_output_tree"], cannot be read,
       from a file or from bytes. Train it again.}
 @item{@racket["reg:quantileerror"] sorts the quantiles of a row in @racket['value], so a row
       whose quantiles crossed has other values. @racket['margin] is the same as before.}]

In bytes from @racket[booster->bytes] only the model is read: give the parameters again.

@racket[trees->dataframe] is new. It gives the trees of a model as one table. The
module @racketmodname[xgboost/plot] is new too: its @racket[plot-importance] draws the importance
of the features, @racket[plot-tree] a tree, and @racket[plot-eval-history] the scores by round.

@section[#:tag "changed-training-0.4"]{Training}

@itemlist[
 @item{The first score comes from the labels for more objectives, and is the exact optimum.
       A model with several outputs has one for each. @racket[(base_score . 0.5)] sets it.}
 @item{@racket[(train dtrain #:rounds 0)] takes the first score too, and predicts it. Give the
       objective and its parameters to @racket[train]: a score that was taken for another
       objective stays, so the rounds have other values, or the objective refuses it.}
 @item{Objectives for several classes, Poisson, gamma, Tweedie, quantiles,
       @racket["reg:absoluteerror"] and @racket["reg:pseudohubererror"] have new derivatives,
       so their trees differ.}
 @item{@racket["count:poisson"] no longer limits a step by itself. For the old limit, set
       @racket[(max_delta_step . 0.7)].}
 @item{Sampled rows and columns are others for the same @tt{seed}. Every booster has its own
       random numbers: in @racket[cv], a fold's model is that of its rows alone.}
 @item{A split takes one category from the others. For groups of categories, as before, set
       @racket[(max_cat_to_onehot . 4)].}
 @item{@racket[learning-rate-scheduler] sets the rate of the round itself, not of the next.}
 @item{The metrics @tt{ndcg}, @tt{map} and @tt{pre} are computed in another way. Early
       stopping also maximizes @tt{ams@"@"} and @tt{interval-regression-accuracy}.}
 @item{@tt{interaction_constraints} hold for the whole path from the root to a split.}
 @item{@tt{scale_pos_weight} is for the logistic objectives only.}
 @item{The boosters @tt{gblinear} and @tt{dart} and the text files of @racket[uri->dmatrix]
       are deprecated, and XGBoost warns of them on the standard error port. For @tt{dart},
       set @tt{rate_drop} without @tt{booster}.}
 @item{There are three more objectives for numbers: @racket["reg:expectileerror"],
       @racket["reg:normal"], for the mean and the logarithm of the variance, and
       @racket["reg:squaredlog1perror"]. @racket[train] in the reference has a table of them.}
 @item{A parameter may be a list of two or more numbers, as in
       @racket[(expectile_alpha 0.1 0.9)].}
 @item{Two objectives are deprecated too. Use @racket["reg:squaredlog1perror"] instead of
       @racket["reg:squaredlogerror"], and @racket["binary:logistic"] with
       @racket[#:output 'margin] instead of @racket["binary:logitraw"].}]

@section[#:tag "changed-errors-0.4"]{Errors}

These calls raise an exception now:

@itemlist[
 @item{an evaluation, @racket[save-model] or @racket[booster->model-bytes] with a new
       @racket[(booster)] before its first round;}
 @item{a training without labels, unless it has an @racket[#:objective-fn];}
 @item{an evaluation set with fewer features than the model, unless it was read from a file;}
 @item{an evaluation set with another number of labels for each row than the training data;}
 @item{the metric @tt{ams@"@"} or @racket["cox-nloglik"] with several labels for each row;}
 @item{the metric @tt{ams@"@"}, @racket["cox-nloglik"] or @racket["mphe"] with one label for
       each row and several outputs, as for several quantiles;}
 @item{another number of outputs, such as another @tt{num_class}, for a model of @tt{gblinear}
       without rounds that has predicted;}
 @item{gradients that are not one for each row and output, also in the first round;}
 @item{@racket[cv] or @racket[dmatrix-slice] of a DMatrix whose bounds are not one for each
       row;}
 @item{@racket[booster-set-feature-types!] with a type that XGBoost does not have, and
       @racket[booster-dump] with a name that has a NUL;}
 @item{@racket[booster-set-param!] with a value that @racket[#:params] does not take, such as
       a vector or a list of one number;}
 @item{an infinite parameter, such as @racket['(eta . +inf.0)] or @racket['(eta . "inf")],
       unless it is @tt{gamma}, @tt{lambda}, @tt{alpha} or @tt{min_child_weight}, and
       @racket["nan"], as NaN was already;}
 @item{an infinite @tt{lambda} with @tt{gblinear}, a @tt{base_score} that is not above 0 with
       @racket["survival:aft"], and @tt{num_trees} for a model without rounds;}
 @item{a round with a weight for each query and an objective that does not rank. With
       @racket["multi:softprob"] it ended the process;}
 @item{a score of @racket["ndcg"] with a weight per row, set after its first score. It ignored
       them;}
 @item{a round or a score of a ranking objective or metric, @racket["survival:cox"] or
       @racket["cox-nloglik"] with a DMatrix whose queries or labels changed after its first use.
       It ended the process, or went by the old ones. Make a new DMatrix;}
 @item{a round with @tt{lambdarank_unbiased} and more rows than in the first. It ended the
       process;}
 @item{@racket[booster-set-param!] with an objective whose parameter is not set yet: give
       both to @racket[train], or set @tt{num_class} first on a new @racket[(booster)];}
 @item{@racket[booster-set-param!], @racket[booster-set-config!] or @racket[#:from] with
       parameters that give a model with rounds another number of outputs, such as another
       @tt{num_class}, or another number of numbers in @tt{quantile_alpha};}
 @item{@racket[booster-set-config!] with the configuration of another objective than the
       model's, or with biases of @tt{lambdarank_unbiased} for more places of a query;}
 @item{a @tt{process_type} of @racket["update"] for a model with @tt{dart}'s weights, with
       another number of outputs in its first rounds, or with trees that give several outputs or
       have fewer features than the model;}
 @item{while such an update runs, another number of outputs, kind of booster or
       @tt{num_parallel_tree}, and a round after one that failed. They ended the process;}
 @item{@racket['approx-interactions], which XGBoost no longer has.}]

A model that is cut off, or whose sizes or node numbers are wrong, could end the process, and
is an error now. An error about a model that cannot be loaded names the function that was called.

@racket[dmatrix-base-margin] and @racket[dmatrix-label] return a list for each row if a row
has several numbers. It was one flat list.

In a parallel thread, one with @racket[#:pool], a DMatrix that cannot be made has its own error
message, and the log callback gets the lines. After a round of a forest that failed, the model
keeps its @tt{learning_rate}. It was divided by the trees of a round.

After a new @tt{base_score} or objective, a model predicts and scores a DMatrix that it has seen
as any other, and so it does while its trees are updated. It kept the old first score, or the
predictions of the old trees.

These work now: several labels for each row in @racket[#:labels], in
@racket[dmatrix-set-label!] and in the @racket[y] of @racket[xgb-regressor-fit] and
@racket[xgb-classifier-fit], such a model in @racket[booster->xgb-classifier-result],
the keyword @racket[#:multi-strategy] of the fits of estimators, @racket['contribs],
@racket['interactions] and the gain of @racket[booster-feature-score] for
@racket["multi_output_tree"], @racket[#:base-margin] with the booster @racket["dart"] in
@racket[inplace-predict], and @racket[booster-dump] for a linear model without rounds, which is
empty.

@racket[quantile-dmatrix] is new: a DMatrix that needs much less memory for training. It is an
error to use it with a model that has a split inside one of its bins, where XGBoost would give
wrong scores. XGBoost 3.0.5 had other bins for the same rows, so a model of 0.4 usually needs a
@racket[dmatrix]. See @secref["guide-quantile"].

The fits of estimators, such as @racket[xgb-regressor-fit], use one by themselves if at least a
fifth of the cells have a value, and need much less memory. Their models and scores do not
change by it, except on a GPU, where the CPU makes the bins now: the model has other numbers,
those of a fit on the CPU. @racket[booster-cache] of such a model has it:
@racket[dmatrix->list] and @racket[dmatrix-show] give the edge of a bin for each value, and it is
an error to slice or save it, or to use it with @racket[cv], another @tt{max_bin}, another tree
method than @racket["hist"] or a model with other bins. Make a @racket[dmatrix] of the data for
these.

@section[#:tag "changed-packages-0.4"]{Packages}

Linux needs glibc 2.28 or later. The native packages are version 0.5, and a library of your own, for
@envvar{XGBOOST_NATIVE_LIB_PATH}, must be built again. @tt{polars} must be version
0.5 or later, and the install also takes @tt{plot-lib} and @tt{pict-lib}.

There are two CUDA builds now, and the install takes the one that fits the driver and the
GPU: see @secref["gpu-training"]. Neither runs on GPUs older than Volta, such as Pascal and
Maxwell, which 0.4 could train on: they use the CPU build. With @envvar{XGBOOST_DEVICE} set to
@litchar{cuda}, the install asks the driver too.
