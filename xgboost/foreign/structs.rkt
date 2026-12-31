#lang racket/base

;; Struct wrappers.
;;
;; DMatrix and Booster are wrapper structs over the raw cpointers from
;; foreign/raw.  Both use `prop:cpointer` so they are accepted directly by
;; typed FFI calls (`_DMatrix`, `_Booster`) — no manual handle extraction is
;; needed when threading them through the raw layer.
;;
;; The cpointer is the first field, so prop:cpointer 0 makes the struct
;; itself stand in for the cpointer.  The struct retains additional Racket
;; data:
;;   dmatrix:  cached row/col counts (avoids a C round-trip per query), how
;;             often its base margin was set, the categories of its columns
;;             of text, as core/categories.rkt has them, whether it was read from a
;;             file, which may leave out the last features, and a table of what was
;;             worked out from its labels, weights and queries, for
;;             dmatrix/metadata.rkt.  `risk-order` is for core/kept-rankings.rkt.
;;   quantile: also the most bins of a feature of numbers, and `cuts`: matrices for which
;;             it is `eq?` have the same bins.  It is only a token: the matrix that the
;;             bins were made for may be collected.
;;   booster:  the list of DMatrix wrappers passed at creation time.  XGBoost
;;             stores those handles as weak references for prediction-cache
;;             invalidation, so they must outlive the booster — keeping them
;;             in a struct field pins their lifetime to ours, no global
;;             retention table required.  `log` is that of the training that made
;;             it, its scores by round with the newest first, `earlier-rounds` how many
;;             rounds the model had before it, and `best-round` its best round, or #f
;;             without early stopping.  `line-capacity` is the buffer size its
;;             evaluation lines need, and `widths` has the number
;;             of values for a row by output.  The rest is for
;;             booster/kept-predictions.rkt:
;;             `entries` has what XGBoost may keep predictions for, and `uses` the
;;             same by DMatrix, which it keeps weakly, and OS thread; `version`
;;             counts what ends complete predictions, and `params` the changes of
;;             parameters.  `derived` and `config-derived` are for
;;             booster/derived.rkt: a box of what was worked out from the attributes
;;             and feature info, and one from the configuration, each with #f for
;;             nothing.  `bins` is the table of booster/bins.rkt.  `scored` and
;;             `trained-on` and `rooms`, two lists, are for core/kept-rankings.rkt, and
;;             `checked` for core/query-limits.rkt.  `margins?` tells whether the data to train
;;             on had base margins, which take the place of the base score.  `update` is
;;             for booster/tree-updates.rkt.
;;
;; The auto-generated struct predicate matches any wrapper, alive or not.
;; The exported `dmatrix?` / `booster?` predicates additionally require the
;; underlying cpointer to still carry its DMatrix / Booster tag, so a wrapper
;; whose handle has been explicitly freed (via the `unsafe` submodule) fails
;; contract checks with a clearer message than the raw FFI tag-mismatch error.
;;
;; The lifetime model: the raw layer's `#:wrap (allocator ...)` auto-registers
;; a finalizer that calls the matching `*-free/raw` deallocator.  An explicit
;; `*-free!` call runs the deallocator — which cancels the finalizer so the
;; free does not execute twice — and flips the cpointer tag so a second
;; explicit free raises `exn:fail:contract` at the contract boundary instead
;; of double-freeing at the C level.

(require ffi/unsafe
         "error.rkt"
         "raw/booster.rkt"
         "raw/dmatrix.rkt")

(provide (struct-out dmatrix-impl)
         dmatrix?
         dmatrix-handle
         dmatrix-rows
         dmatrix-cols
         (struct-out quantile-dmatrix-impl)
         quantile-dmatrix?
         wrap-dmatrix
         dmatrix-free!
         (struct-out booster-impl)
         (struct-out trained-on)
         booster?
         booster-handle
         booster-cache
         wrap-booster
         booster-free!)

(struct dmatrix-impl (handle rows cols
                             [categories #:mutable]
                             from-file?
                             [derived #:mutable]
                             [risk-order #:mutable]
                             [margin-changes #:auto #:mutable])
  #:auto-value 0
  #:reflection-name 'dmatrix
  #:property prop:cpointer 0
  #:property prop:custom-write
  (lambda (dm port _mode)
    (fprintf port "#<dmatrix:~ax~a>"
             (dmatrix-impl-rows dm)
             (dmatrix-impl-cols dm))))

(define (dmatrix? v)
  (and (dmatrix-impl? v) (DMatrix? v)))

(define dmatrix-handle dmatrix-impl-handle)
(define dmatrix-rows dmatrix-impl-rows)
(define dmatrix-cols dmatrix-impl-cols)

(struct quantile-dmatrix-impl dmatrix-impl (max-bin [cuts #:mutable])
  #:reflection-name 'quantile-dmatrix
  #:property prop:custom-write
  (lambda (dm port _mode)
    (fprintf port "#<quantile-dmatrix:~ax~a>"
             (dmatrix-impl-rows dm)
             (dmatrix-impl-cols dm))))

(define (quantile-dmatrix? v)
  (and (quantile-dmatrix-impl? v) (DMatrix? v)))

(define (wrap-dmatrix h #:from-file? [from-file? #f])
  (dmatrix-impl h
                (xgb-check 'wrap-dmatrix (xgb-dmatrix-num-row/raw h))
                (xgb-check 'wrap-dmatrix (xgb-dmatrix-num-col/raw h))
                '()
                from-file?
                (make-hasheq)
                #f))

(define (dmatrix-free! dm)
  (define h (dmatrix-handle dm))
  (when (cpointer-has-tag? h 'DMatrix)
    (xgb-check 'dmatrix-free!
               (xgb-dmatrix-free/raw h))))

(struct booster-impl (handle [cache #:mutable]
                             [log #:mutable]
                             [earlier-rounds #:mutable]
                             [best-round #:mutable]
                             [line-capacity #:mutable]
                             uses
                             widths
                             [entries #:mutable]
                             [version #:mutable]
                             [params #:mutable]
                             [first-scores #:mutable]
                             [derived #:mutable]
                             [config-derived #:mutable]
                             [rate #:mutable]
                             [bins #:mutable]
                             [scored #:mutable]
                             [trained-on #:mutable]
                             [rooms #:mutable]
                             [checked #:mutable]
                             [margins? #:mutable]
                             [update #:mutable])
  #:reflection-name 'booster
  #:property prop:cpointer 0
  #:property prop:custom-write
  (lambda (_b port _mode)
    (fprintf port "#<booster>")))

(define (booster? v)
  (and (booster-impl? v) (Booster? v)))

(define booster-handle booster-impl-handle)
(define booster-cache booster-impl-cache)

(define (wrap-booster h cache)
  (booster-impl h cache '() 0 #f 512 (make-weak-hasheq) (make-hasheq) '(() . ()) 0 0 0 (box #f)
                (box #f) (box #f) (make-weak-hasheq) (make-weak-hasheq) '() '(#f) #f #f #f))

;; What a ranking objective has kept: the DMatrix that it ranked, the state of its data, and
;; the parameters of the objective then.  XGBoost knows the DMatrix by its address, which
;; another one would get if it were not kept.  certain?: #f if it may not have ranked it.
;;
;; `rooms` has pairs: the most rows, and the most places of a query, that lambdarank_unbiased
;; has room for since the first round, or #f for no room.  Any of them may be right.
(struct trained-on (dm state params certain?) #:authentic)

(define (booster-free! b)
  (define h (booster-handle b))
  (when (cpointer-has-tag? h 'Booster)
    (xgb-check 'booster-free!
               (begin0 (xgb-booster-free/raw h)
                       (set-cpointer-tag! h 'Booster-freed)))))
