#lang racket/base

;; Facade of the plots. `xgboost` does not export them, so that it does not load the plot
;; library.
#|review: ignore|#

(require (only-in pict pict?)
         (only-in plot/no-gui renderer2d?)
         racket/contract
         (only-in "core/model-contracts.rkt"
                  drawn-model/c
                  history/c
                  importance-type/c
                  metric/c
                  scored-model/c
                  tree-index/c)
         (only-in "plot/history.rkt" eval-history-renderers plot-eval-history)
         (only-in "plot/image.rkt" image-path/c)
         (only-in "plot/importance.rkt" importance-renderers plot-importance)
         (only-in "plot/tree.rkt" plot-tree))

(provide
 image-path/c
 (contract-out
  [eval-history-renderers
   (->i ([history history/c])
        (#:metric [metric (history) (metric/c history)])
        [result (listof renderer2d?)])]
  [importance-renderers
   (->i ([model (scored-model/c 'importance-renderers)])
        (#:importance-type [importance-type (model)
                                            (importance-type/c 'importance-renderers model)]
         #:max-num-features [max-num-features (or/c #f exact-positive-integer?)]
         #:show-values? [show-values? any/c]
         #:values-format [values-format (-> real? string?)])
        [result (listof renderer2d?)])]
  [plot-eval-history
   (->i ([history history/c])
        (#:metric [metric (history) (metric/c history)]
         #:title [title (or/c #f string?)]
         #:width [width exact-positive-integer?]
         #:height [height (or/c #f exact-positive-integer?)]
         #:out-file [out-file (or/c #f image-path/c)])
        [result pict?])]
  [plot-importance
   (->i ([model (scored-model/c 'plot-importance)])
        (#:importance-type [importance-type (model) (importance-type/c 'plot-importance model)]
         #:max-num-features [max-num-features (or/c #f exact-positive-integer?)]
         #:show-values? [show-values? any/c]
         #:values-format [values-format (-> real? string?)]
         #:title [title (or/c #f string?)]
         #:x-label [x-label (or/c #f string?)]
         #:y-label [y-label (or/c #f string?)]
         #:width [width exact-positive-integer?]
         #:height [height (or/c #f exact-positive-integer?)]
         #:out-file [out-file (or/c #f image-path/c)])
        [result pict?])]
  [plot-tree
   (->i ([model (drawn-model/c 'plot-tree)])
        (#:tree-idx [tree-idx (model) (tree-index/c 'plot-tree model)]
         #:with-stats? [with-stats? any/c]
         #:rankdir [rankdir (or/c "TB" "LR")]
         #:out-file [out-file (or/c #f image-path/c)])
        [result pict?])]))
