#lang racket/base

(require (for-label (only-in datasets/core
                             dataset-missing
                             dataset-table
                             dataset-table-column
                             dataset-table?
                             load-dataset-table)
                    ffi/vector
                    (only-in pict pict?)
                    (only-in plot
                             no-ticks
                             plot-height
                             plot-pict
                             plot-title
                             plot-width
                             plot-y-ticks
                             plot-y-transform
                             vrule)
                    (only-in plot/utils renderer2d?)
                    (only-in polars dataframe? series?)
                    racket/base
                    racket/contract/base
                    racket/dict
                    (only-in racket/flonum flvector flvector?)
                    (only-in racket/list flatten make-list)
                    "../../main.rkt"
                    "../../plot.rkt")
         (only-in racket/contract/base -> any any/c contract-out)
         (only-in scribble/example examples)
         (only-in "../utils.rkt" close-xgboost-eval make-xgboost-eval))

(provide (all-from-out scribble/example "../utils.rkt")
         (contract-out [make-reference-eval (-> (-> any/c any))])
         (for-label (all-from-out datasets/core
                                  ffi/vector
                                  pict
                                  plot
                                  plot/utils
                                  polars
                                  racket/base
                                  racket/contract/base
                                  racket/dict
                                  racket/flonum
                                  racket/list
                                  "../../main.rkt"
                                  "../../plot.rkt")))

(define (make-reference-eval)
  (define ev (make-xgboost-eval))
  (ev '(require xgboost))
  ev)
