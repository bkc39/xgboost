#lang scribble/manual

@(require (for-label racket/base
                     "../../main.rkt"
                     "../../plot.rkt"))

@title[#:tag "changes-since-0.4"]{Changes since 0.4}

XGBoost is 3.5.0 now; it was 3.0.5. Programs keep their form. The notes of the releases
between them have the details:
@hyperlink["https://github.com/dmlc/xgboost/releases"]{XGBoost releases}.

@section[#:tag "notice-0.4"]{What to do or expect}

@itemlist[
 @item{Train a model with multi-output trees, those of @racket["multi_output_tree"], again.
       An old one cannot be read, from a file or from bytes. Every other saved model loads and
       can be continued, with its categories.}
 @item{A saved model predicts the same, but @racket["reg:quantileerror"] sorts the quantiles of a
       row in @racket['value] now, so a row whose quantiles crossed has other values.
       @racket['margin] is the same as before.}
 @item{Of old bytes from @racket[booster->bytes] only the model is read: give the parameters
       again.}
 @item{A new model has other numbers than 0.4 gave for the same data:
       the @seclink["changed-training-0.4"]{section on training} says why.}
 @item{@racket["count:poisson"] no longer limits a step by itself. For the old limit, set
       @racket[(max_delta_step . 0.7)].}
 @item{A split takes one category from the others. For groups of categories, as before, set
       @racket[(max_cat_to_onehot . 4)].}
 @item{GPUs older than Volta, such as Pascal and Maxwell, use the CPU build. In 0.4 they could
       train.}
 @item{A native library of your own, for @envvar{XGBOOST_NATIVE_LIB_PATH}, must be built again.}
 @item{Linux needs glibc 2.28 or later.}]

@section[#:tag "new-0.4"]{New}

@itemlist[
 @item{Several labels for each row, in @racket[#:labels], in @racket[dmatrix-set-label!], and in
       the @racket[y] of @racket[xgb-regressor-fit] and @racket[xgb-classifier-fit], which have
       the keyword @racket[#:multi-strategy] too: see @secref["several-targets"].
       @racket[booster->xgb-classifier-result] takes such a model, and
       @racket["multi_output_tree"] has @racket['contribs], @racket['interactions] and the gain
       of @racket[booster-feature-score].}
 @item{The objectives @racket["reg:expectileerror"] and @racket["reg:normal"], which give a range
       for each prediction: see @secref["ranges"]. A third, @racket["reg:squaredlog1perror"],
       is in @secref["named-objectives"].}
 @item{A list of two or more numbers as a parameter, as in @racket[(expectile_alpha 0.1 0.9)].}
 @item{@racket[quantile-dmatrix], a DMatrix that needs much less memory for training: see
       @secref["guide-quantile"].}
 @item{Less memory in the fits, such as @racket[xgb-regressor-fit]. They make such a DMatrix
       themselves if at least a fifth of the cells have a value. Their models and scores do not
       change by it, except on a GPU: the CPU makes the bins now, and the model has the numbers of
       a fit on the CPU.}
 @item{@racket[trees->dataframe], the trees of a model as one table: see
       @secref["inspection"].}
 @item{Three plots, from the module @racketmodname[xgboost/plot]: @racket[plot-importance] draws
       the @seclink["importances"]{importance of the features}, @racket[plot-tree]
       @seclink["tree-picture"]{a tree}, and @racket[plot-eval-history]
       @seclink["early-stopping"]{the scores by round}.}
 @item{Two CUDA builds, for CUDA 12 and CUDA 13. The install takes the one that fits the driver
       and the GPU: see @secref["gpu-training"]. With @envvar{XGBOOST_DEVICE} set to
       @litchar{cuda}, it asks the driver too.}
 @item{@racket[#:base-margin] with the booster @racket["dart"] in @racket[inplace-predict], and
       @racket[booster-dump] for a linear model without rounds, which is empty.}]

@section[#:tag "changed-training-0.4"]{Training}

New models differ for these reasons:

@itemlist[
 @item{The first score comes from the labels for more objectives, and is the exact optimum.
       A model with several outputs has one for each. @racket[(base_score . 0.5)] sets it.}
 @item{Objectives for several classes, Poisson, gamma, Tweedie, quantiles,
       @racket["reg:absoluteerror"] and @racket["reg:pseudohubererror"] have new derivatives,
       so their trees differ.}
 @item{Sampled rows and columns are others for the same @tt{seed}. Every booster has its own
       random numbers: in @racket[cv], a fold's model is that of its rows alone.}
 @item{@racket[learning-rate-scheduler] sets the rate of the round itself, not of the next.}
 @item{@tt{interaction_constraints} hold for the whole path from the root to a split.}
 @item{@tt{scale_pos_weight} is for the logistic objectives only.}]

Also:

@itemlist[
 @item{The metrics @tt{ndcg}, @tt{map} and @tt{pre} are computed in another way. Early
       stopping also maximizes @tt{ams@"@"} and @tt{interval-regression-accuracy}.}
 @item{@racket[(train dtrain #:rounds 0)] takes the first score too, and predicts it. Give the
       objective and its parameters to @racket[train]: a score that was taken for another
       objective stays, so the rounds have other values, or the objective refuses it.}
 @item{After a round of a forest that failed, the model keeps its @tt{learning_rate}. It was
       divided by the trees of a round.}
 @item{XGBoost deprecates these, and warns of them on the standard error port:

       @tabular[#:style 'boxed #:column-properties '(left left) #:row-properties '(bottom-border ())
        (list
         (list @bold{Deprecated} @bold{Instead})
         (list @elem{the booster @tt{gblinear}} "none")
         (list @elem{the booster @tt{dart}} @elem{@tt{rate_drop} without @tt{booster}})
         (list @elem{the text files of @racket[uri->dmatrix]}
               @elem{@racket[dmatrix] or @racket[csr->dmatrix]})
         (list @racket["reg:squaredlogerror"] @racket["reg:squaredlog1perror"])
         (list @racket["binary:logitraw"]
               @elem{@racket["binary:logistic"], with @racket[#:output 'margin]}))]}]

@section[#:tag "changed-models-0.4"]{Models and data}

@itemlist[
 @item{@racket[dmatrix-label] and @racket[dmatrix-base-margin] return a list for each row if a
       row has several numbers. It was one flat list.}
 @item{The @racket[booster-cache] of a fit may have bins in place of the values.
       @racket[dmatrix->list] and @racket[dmatrix-show] then give the edge of a bin for each value,
       and it is an error to slice or save such a DMatrix, or to use it with @racket[cv], another
       @tt{max_bin}, another tree method than @racket["hist"] or a model with other bins. Make a
       @racket[dmatrix] of the data for these.}
 @item{A model of 0.4 usually needs a @racket[dmatrix], not a @racket[quantile-dmatrix], as XGBoost
       3.0.5 had other bins for the same rows. Where XGBoost would give wrong scores, it is an
       error.}
 @item{After a new @tt{base_score} or objective, a model predicts and scores a DMatrix that it has
       seen as any other, and so it does while its trees are updated. It kept the old first score,
       or the predictions of the old trees.}
 @item{In a parallel thread, one with @racket[#:pool], a DMatrix that cannot be made has its own
       error message, and the log callback gets the lines.}]

@section[#:tag "changed-errors-0.4"]{Errors}

These calls raise an exception now. A program that worked in 0.4 could have one of the first
group:

@itemlist[
 @item{a round or a score of a ranking objective or metric, @racket["survival:cox"] or
       @racket["cox-nloglik"] with a DMatrix whose queries or labels changed after its first use.
       It went by the old ones, or ended the process. Make a new DMatrix;}
 @item{a score of @racket["ndcg"] with a weight for each row, set after its first score. It
       ignored them;}
 @item{a round with a weight for each query and an objective that does not rank;}
 @item{an evaluation set with fewer features than the model, unless it was read from a file;}
 @item{a training without labels, unless it has an @racket[#:objective-fn];}
 @item{gradients that are not one for each row and output, also in the first round;}
 @item{@racket[booster-set-param!] with an objective whose parameter is not set yet: give
       both to @racket[train], or set @tt{num_class} first on a new @racket[(booster)];}
 @item{@racket[booster-set-param!] with a value that @racket[#:params] does not take, such as
       a vector or a list of one number;}
 @item{an infinite parameter, such as @racket['(eta . +inf.0)] or @racket['(eta . "inf")],
       unless it is @tt{gamma}, @tt{lambda}, @tt{alpha} or @tt{min_child_weight}, and
       @racket["nan"], as NaN was already;}
 @item{@racket['approx-interactions], which XGBoost no longer has.}]

Another number of outputs or labels than the model's:

@itemlist[
 @item{@racket[booster-set-param!], @racket[booster-set-config!] or @racket[#:from] with
       parameters that give a model with rounds another number of outputs, such as another
       @tt{num_class}, or another number of numbers in @tt{quantile_alpha}. For @tt{gblinear},
       a model without rounds that has predicted counts too;}
 @item{an evaluation set with another number of labels for each row than the training data;}
 @item{the metric @tt{ams@"@"} or @racket["cox-nloglik"] with several labels for each row;}
 @item{the metric @tt{ams@"@"}, @racket["cox-nloglik"] or @racket["mphe"] with one label for
       each row and several outputs, as for several quantiles.}]

And these:

@itemlist[
 @item{an evaluation, @racket[save-model] or @racket[booster->model-bytes] with a new
       @racket[(booster)] before its first round;}
 @item{@racket[cv] or @racket[dmatrix-slice] of a DMatrix whose bounds are not one for each
       row;}
 @item{@racket[booster-set-feature-types!] with a type that XGBoost does not have, and
       @racket[booster-dump] with a name that has a NUL;}
 @item{an infinite @tt{lambda} with @tt{gblinear}, a @tt{base_score} that is not above 0 with
       @racket["survival:aft"], and @tt{num_trees} for a model without rounds;}
 @item{@racket[booster-set-config!] with the configuration of another objective than the
       model's, or with biases of @tt{lambdarank_unbiased} for more places of a query;}
 @item{a @tt{process_type} of @racket["update"] for a model with @tt{dart}'s weights, with
       another number of outputs in its first rounds, or with trees that give several outputs or
       have fewer features than the model.}]

Mistakes that ended the process are errors too, such as a model file that is cut off. An error
about a model that cannot be loaded names the function that was called.

@section[#:tag "changed-packages-0.4"]{Packages}

The native packages are version 0.5. @tt{polars} must be version 0.5 or later, and the install
also takes @tt{plot-lib} and @tt{pict-lib}.
