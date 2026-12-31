#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-boosters"]{Boosters}

@defproc[(booster? [v any/c]) boolean?]{
Returns @racket[#t] when @racket[v] is a high-level Booster value produced by
@racket[train], @racket[load-model], or @racket[model-bytes->booster].
}

@defproc[(booster) booster?]{
Creates a booster with no trees and no training data. Before its first round it has no
model: a prediction, an evaluation, a dump or @racket[save-model] raises
@racket[exn:fail:contract].
}

@defproc[(booster-cache [booster booster?]) (listof dmatrix?)]{
Returns the list of DMatrices the Booster retains alive (the training
DMatrix followed by any @racket[#:evals] DMatrices). Those of a fit, such as
@racket[xgb-regressor-fit], may be @racket[quantile-dmatrix]es, which have bins in place of the
values and do not work with all functions.
}

@defproc[(booster-num-feature [booster booster?]) exact-nonnegative-integer?]{
Returns the number of features the Booster was trained on.
}

@defproc[(booster-boosted-rounds [booster booster?])
         exact-nonnegative-integer?]{
Returns how many boosting rounds the Booster has been trained for.
}

@defproc[(booster-reset! [booster booster?]) void?]{
Releases internal training caches without resetting the trained model.
@racket[booster-boosted-rounds] is unchanged after reset.
}

@defproc[(booster-slice [booster booster?]
                        [begin-layer exact-integer?]
                        [end-layer exact-integer?]
                        [step exact-positive-integer? 1])
         booster?]{
Returns a fresh Booster containing only the trees in the half-open layer
range from @racket[begin-layer] (inclusive) to @racket[end-layer]
(exclusive), @racket[0] for the end of the model: the first, and every @racket[step]-th
after it. The range must be of rounds that the model has. The result is independent of
@racket[booster] and shares no XGBoost-internal state; it has neither a best round nor an
evaluation history.
}

@defproc[(booster-set-param! [booster booster?]
                             [key any/c]
                             [value param-value/c])
         void?]{
Sets a single XGBoost parameter. Keys and values are coerced through the
same rules as @racket[train]'s @racket[#:params]. XGBoost checks each parameter when it is
set: set @tt{num_class} before an objective for classes. Give
@racket["reg:quantileerror"] and @racket["reg:expectileerror"] to @racket[train], with their
alphas: XGBoost forgets the alphas that are set before the objective.

After an error the model is as it was: it predicts the same and saves as the same bytes. A
parameter that does not fit a model with rounds is an error, here and in @racket[train] with
@racket[#:from]:

@itemlist[
 @item{another number of classes, labels or alphas, though not other alphas of the same
       number;}
 @item{an objective with other outputs, such as @racket["reg:squarederror"] for a model of
       three classes or of @racket["reg:normal"];}
 @item{another kind of booster;}
 @item{a @tt{base_score} that is not above 0 for @racket["survival:aft"], or an infinite
       @tt{lambda} for @tt{gblinear}.}]

A new booster refuses the last of these in its first round, and @tt{num_trees} here: that is the
number of trees that a model has. For a forest, set @tt{num_parallel_tree}.

With a @tt{process_type} of @racket["update"], rounds change the trees of the model and add
none. The model has no rounds then, and predicts its first score. Each round updates the trees
of the next old one and adds them, so train as many rounds as the model had:

@racketblock[
(define rounds (booster-boosted-rounds model))
(define refreshed
  (train dnew
         #:from model
         #:rounds rounds
         #:params '((process_type . "update") (updater . "refresh"))))]

XGBoost goes back to the updaters of the @tt{tree_method} with each change of the parameters, so
name @racket["refresh"] or @racket["prune"] in each. These are errors:

@itemlist[
 @item{an update of a model with @tt{dart}'s weights, of trees that give several outputs, as
       with the @tt{multi_strategy} @racket["multi_output_tree"], or of rounds that differ in
       the number of trees;}
 @item{until all rounds are updated, another number of outputs, kind of booster or
       @tt{num_parallel_tree}, or that @tt{multi_strategy};}
 @item{a round after one that failed, as the model may have lost trees. Load it again.}]
}

@section{Booster Attributes and Configuration}

@deftogether[(@defproc[(booster-set-attr! [booster booster?]
                                          [key string?] [value string?]) void?]
              @defproc[(booster-attr [booster booster?] [key string?])
                       (or/c #f string?)]
              @defproc[(booster-attr-names [booster booster?])
                       (listof string?)]
              @defproc[(booster-delete-attr! [booster booster?] [key string?])
                       void?])]{
Read, write, list, and delete user-defined string attributes on
@racket[booster]. @racket[booster-attr] returns @racket[#f] when the key is
absent. @racket[booster-set-attr!] refuses the key @racket["xgboost-rkt:categories"], as
the categories of another model would give wrong codes; see
@secref["reference-categories"].
}

@deftogether[(@defproc[(booster-set-feature-names! [booster booster?]
                                                   [names (listof string?)])
                       void?]
              @defproc[(booster-set-feature-types! [booster booster?]
                                                   [types (listof string?)])
                       void?]
              @defproc[(booster-feature-names [booster booster?])
                       (listof string?)]
              @defproc[(booster-feature-types [booster booster?])
                       (listof string?)])]{
Read and write the feature-name and feature-type metadata stored on
@racket[booster]. The names must be as @racket[dmatrix-set-feature-names!] takes
them, and the types as @racket[dmatrix-set-feature-types!] does, but their number is not
checked; @racket['()] clears them.
}

@defproc[(booster-config [booster booster?]) string?]{
Returns @racket[booster]'s configuration as a JSON string. The shape is
XGBoost's wire format; treat it as opaque.
}

@defproc[(booster-set-config! [booster booster?] [config string?]) void?]{
Loads a JSON configuration produced by @racket[booster-config]. For a model that
has trained or was loaded, one of another objective or another number of outputs is an error,
and so is one whose biases of @tt{lambdarank_unbiased} are for more places of a query than
those that the model learns.
After an error the model is as it was.
}

@section[#:tag "reference-trees"]{Trees and Importances}

@defproc[(booster-dump [booster booster?]
                       [#:format format (or/c "text" "json" "dot") "text"]
                       [#:with-stats? with-stats? any/c #f]
                       [#:feature-names feature-names (or/c #f (listof string?)) #f]
                       [#:feature-types feature-types (or/c #f (listof string?)) #f])
         (listof string?)]{
Returns one string per tree in @racket[booster]. Pass
@racket[#:feature-names] and @racket[#:feature-types] together to substitute
human-readable names into the dump. The names may have any character but NUL; the types
are those of @racket[dmatrix-set-feature-types!].

A model without rounds gives @racket['()]. A linear model, with the booster @tt{gblinear}, has
no trees, and gives one string with its coefficients. Without rounds it has none, or zeros once it
has predicted.
}

@defproc[(booster-feature-score [booster booster?]
                                [#:importance-type importance-type string?
                                                   "weight"]
                                [#:feature-names feature-names
                                                 (or/c #f (listof string?))
                                                 #f]
                                [#:config config (or/c #f string?) #f])
         (hash/c symbol? any/c)]{
Returns a hash with keys @racket['features], @racket['shape], and
@racket['scores] describing per-feature importance. Pass
@racket[#:importance-type] to choose @racket["weight"], @racket["gain"], or
similar XGBoost importance modes.

The scores of a linear model are its coefficients, and it is an error if it has none yet.
}

@defproc[(trees->dataframe [model model/c]) dataframe?]{
Returns the trees of @racket[model], a booster or the result of a fit, as a Polars DataFrame:
a row for each node, with the columns of Python's @tt{trees_to_dataframe}, sorted by
@tt{Tree}, @tt{Node} and @tt{Target}.

@itemlist[
 @item{@tt{Tree}, @tt{Target} and @tt{Node} are numbers from 0, and @tt{ID} is
  @racket["tree-node"]. @tt{Target} is the output that the tree adds to. A leaf of a
  @racket["multi_output_tree"] has a row for each output, and its splits have a null.}
 @item{@tt{Feature} is the name of a feature, or @racket["Leaf"].}
 @item{A row whose number is less than @tt{Split} goes to the node @tt{Yes}, others to
  @tt{No}, and a missing value to @tt{Missing}. Both numbers are compared as 32-bit floats.}
 @item{A split of categories has their codes in @tt{Category}, and goes to @tt{Yes} for these.
  @racket[booster-categories] has the names, in the order of the codes.}
 @item{A split of a boolean column has a null in @tt{Split}. @tt{No} is the branch of missing
  values and @tt{Yes} the other one, whichever is true. @racket[plot-tree] shows the
  condition.}
 @item{@tt{Gain} is the gain of a split, or the value of a leaf. With dropout, as in
  @racket["dart"], a leaf's value is without the weight of its tree. @tt{Cover} is the sum
  of the second derivatives of the node's rows.}]

A linear model has no trees, and is an error.
}
