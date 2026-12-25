#lang scribble/manual

@(require (for-label racket/base
                     racket/contract
                     "../../main.rkt"))

@title[#:tag "parameters"]{Setting Parameters}

XGBoost is configured by a set of string-keyed parameters — the objective, tree
depth, learning rate, and so on. The Racket API lets you pass them in two
complementary ways.

@section{The @racket[#:params] bundle}

@racket[#:params] takes a hash or association list of parameters. Keys may be
strings, symbols, or keywords; symbol and keyword keys are normalized to
XGBoost's underscore style (hyphens become underscores), and values are
converted to strings before reaching the native layer:

@racketblock[
(train dtrain
       #:params '((objective  . "reg:squarederror")
                  (max-depth  . 3)
                  (eta        . 0.1)
                  (tree-method . "hist")))
]

Here @racket['max-depth] reaches XGBoost as @racket["max_depth"], and the
numeric @racket[3] becomes @racket["3"].

@section{Keyword conveniences}

The most common parameters also have dedicated keywords on @racket[train]:
@racket[#:objective], @racket[#:eta], @racket[#:max-depth], @racket[#:num-class],
@racket[#:eval-metric], and @racket[#:verbosity]. They are applied @emph{after}
@racket[#:params], so a keyword overrides any same-named entry in the bundle:

@racketblock[
(train dtrain
       #:objective "binary:logistic"
       #:max-depth 3
       #:eta 0.3
       #:verbosity 0
       #:rounds 30)
]

@section{Categorical splits}

A split of a categorical feature sends some categories to one side. With fewer
categories than @racket["max_cat_to_onehot"] it sends just one, and
@racket["max_cat_threshold"] is the most that it considers:

@racketblock[
(train houses
       #:labels "price"
       #:categorical #t
       #:params '((max-cat-to-onehot . 8)
                  (max-cat-threshold . 32)))
]

The tree method must be @racket["hist"], the default, or @racket["approx"].

@section{Evaluation sets}

To watch performance on held-out data during training, pass @racket[#:evals] —
a list of @racket[(cons name dmatrix)] pairs. @racket[train] computes the metrics
of each set after every round, and prints them under the names you choose:

@racketblock[
(train dtrain
       #:evals (list (cons "train" dtrain)
                     (cons "eval"  deval))
       #:objective "reg:squarederror"
       #:eval-metric '("mae" "rmse")
       #:rounds 30)
]

@secref["early-stopping"] shows how to read the scores, and how to stop when they
no longer improve.

@section{Updating a booster's parameters}

A parameter can also be set on an existing booster with
@racket[booster-set-param!], which uses the same key/value coercion as
@racket[#:params]:

@racketblock[
(booster-set-param! model "tree_method" "hist")
]
