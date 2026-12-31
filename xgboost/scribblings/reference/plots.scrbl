#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-plots"]{Plots}

@defmodule[xgboost/plot]

@racketmodname[xgboost] does not export these, so that it does not load the plot library. Each
picture is a @racket[pict?]. On Linux they need the libraries cairo and pango, and a font, but
no display.

@defproc[(plot-importance [model model/c]
           [#:importance-type importance-type
            (or/c "weight" "gain" "cover" "total_gain" "total_cover") "weight"]
           [#:max-num-features max-num-features (or/c #f exact-positive-integer?) #f]
           [#:show-values? show-values? any/c #t]
           [#:values-format values-format (-> real? string?) _four-digits]
           [#:title title (or/c #f string?) "Feature importance"]
           [#:x-label x-label (or/c #f string?) "Importance score"]
           [#:y-label y-label (or/c #f string?) "Features"]
           [#:width width exact-positive-integer? (plot-width)]
           [#:height height (or/c #f exact-positive-integer?) #f]
           [#:out-file out-file (or/c #f image-path/c) #f]) pict?]{
Draws a bar for each feature that has a score in @racket[booster-feature-score], the largest
on top, or only the @racket[max-num-features] largest. @racket[values-format] writes the
number beside a bar, by default with four significant digits. A @racket[height] of
@racket[#f] is @racket[(plot-height)], or more if the names need it, up to 32,767 pixels:
a PNG file cannot be larger.

A name wider than two fifths of the picture is shortened in the middle. Names that would look
the same are shortened at the start and end instead. A larger @racket[width] shows more.

A linear model has only @racket["weight"], its coefficients, and is an error if it has several
outputs. A model without scores, such as one without splits, is an error too.

@racket[out-file] also writes the picture to a file.
}

@defproc[(importance-renderers [model model/c]
           [#:importance-type importance-type
            (or/c "weight" "gain" "cover" "total_gain" "total_cover") "weight"]
           [#:max-num-features max-num-features (or/c #f exact-positive-integer?) #f]
           [#:show-values? show-values? any/c #t]
           [#:values-format values-format (-> real? string?) _four-digits])
         (listof renderer2d?)]{
Returns the renderers of @racket[plot-importance], without the labels of the axes, for
@racket[plot-pict] and to combine with others. They are for a picture as wide as
@racket[(plot-width)]. With others, turn off the numbers of the y axis, which would mix with
the names:

@racketblock[
(parameterize ([plot-y-ticks no-ticks])
  (plot-pict (list (importance-renderers model) (vrule 10))))]
}

@defproc[(plot-tree [model model/c]
           [#:tree-idx tree-idx exact-nonnegative-integer? 0]
           [#:with-stats? with-stats? any/c #f]
           [#:rankdir rankdir (or/c "TB" "LR") "TB"]
           [#:out-file out-file (or/c #f image-path/c) #f]) pict?]{
Draws the tree of number @racket[tree-idx], from 0, without Graphviz. A model of several classes
has a tree for each class in every round.

A box has the condition of a split, or the value of a leaf. A row for which the condition is true
takes the branch @tt{yes}, and one without a value the branch that is @tt{missing} too. A
threshold has six significant digits, or all of its whole part if that is longer, and an exponent
from 10,000,000,000 on. Other numbers have four digits.

A split of categories has their names, or their codes if the model does not have the names. It
shows at most five, and how many more there are, as does a leaf with several values. The condition
on a boolean column is @tt{flag is false}. A split that only separates the rows with a value from
those without has @tt{flag is true or false}, or @tt{flag is neither true nor false}. A name with a
control character, or that could be read as something else, is written as @racket[write] does. Long
names are shortened.

@racket[with-stats?] adds the @tt{Gain} and @tt{Cover} of @racket[trees->dataframe], which has all
of a tree in full.

@racket[rankdir] is @racket["TB"], downwards, or @racket["LR"], to the right, which suits trees
deeper than three. A picture of more than 32,767 pixels in width or height is an error, unless
@racket[out-file] has it in another format than PNG. A model without trees is an error too.

@racket[out-file] also writes the picture to a file.
}

@defproc[(plot-eval-history [history (or/c model/c eval-history/c)]
           [#:metric metric (or/c #f string?) #f]
           [#:title title (or/c #f string?) (plot-title)]
           [#:width width exact-positive-integer? (plot-width)]
           [#:height height (or/c #f exact-positive-integer?) #f]
           [#:out-file out-file (or/c #f image-path/c) #f]) pict?]{
Draws the scores of each evaluation set by round, for a trained model or for what
@racket[booster-eval-history] returned. Each metric has a plot of @racket[width] and
@racket[height], one below the other. With @racket[metric] there is only that one. A
@racket[height] of @racket[#f] is @racket[(plot-height)], or more if the legend needs it. A
picture of more than 32,767 pixels in width or height is an error, unless @racket[out-file] has it
in another format than PNG.

A dotted line marks the best round of a model if the training that gave the scores had early
stopping. The rounds
of a model that continues another, with @racket[#:from], follow those of the other. A score
that is not a finite number leaves a gap. Long names are shortened.

A model that was loaded, sliced or trained without evaluation sets has no scores, and is an
error.

@racket[out-file] also writes the picture to a file.
}

@defproc[(eval-history-renderers [history (or/c model/c eval-history/c)]
           [#:metric metric (or/c #f string?) #f])
         (listof renderer2d?)]{
Returns the renderers of the plot of one metric, by default the first, for @racket[plot-pict] and
to combine with others:

@racketblock[
(plot-pict (list (eval-history-renderers model #:metric "rmse") (vrule 10)))]

For a logarithmic axis, set @racket[plot-y-transform] around both calls.
}

@defthing[image-path/c flat-contract?]{
The path of a picture: a @racket[path-string?] that ends in @filepath{.png},
@filepath{.pdf}, @filepath{.svg} or @filepath{.eps}, in capitals or not. An existing file is
replaced once all of the new picture is written.
}
