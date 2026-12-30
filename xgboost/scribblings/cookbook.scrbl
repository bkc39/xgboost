#lang scribble/manual

@(require scribble/lp-include
          (for-label datasets/core
                     racket/base))

@title[#:tag '("examples" "cookbook" "Demo_Helpers") #:style 'toc]{Modeling Cookbook}

Each page is a @deftech{literate program}: its code is a file of
@filepath{xgboost/examples/}. The parts after @tt{<*>}, put after @tt{#lang racket/base}, are
the whole program. Run a page with @exec{racket} to see its results, such as

@commandline{racket -l- xgboost/examples/34-classifier}

The data comes from @racketmodname[datasets/core], or from a file of this package, so no page
needs a network. The results may differ a little on another machine.

@local-table-of-contents[]

@lp-include["../examples/34-classifier.rkt"]
@lp-include["../examples/35-regressor.rkt"]
@lp-include["../examples/37-random-forest.rkt"]
@lp-include["../examples/36-ranker.rkt"]
@lp-include["../examples/33-categorical.rkt"]
@lp-include["../examples/30-iris-polars.rkt"]
@lp-include["../examples/32-cross-validation.rkt"]
@lp-include["../examples/38-quantile-dmatrix.rkt"]
@lp-include["../examples/28-param-recipes.rkt"]
@lp-include["../examples/31-callbacks.rkt"]
@lp-include["../examples/07-robust-regression.rkt"]
@lp-include["../examples/08-quantile-regression.rkt"]
@lp-include["../examples/09-poisson-bikes.rkt"]
@lp-include["../examples/10-aft-survival.rkt"]
@lp-include["../examples/26-booster-snapshot.rkt"]
@lp-include["../examples/19-booster-dumps-feature-scores.rkt"]
@lp-include["../examples/20-inplace-predict-dense.rkt"]
@lp-include["../examples/24-cuda-regression.rkt"]
