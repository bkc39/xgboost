#lang racket/base

;; raco review does not expand `contract-out`, so it would report each entry below as
;; "provided but not defined".
#|review: ignore|#

(require (for-syntax racket/base)
         racket/contract
         syntax/parse/define
         "core/category-contracts.rkt"
         "core/classes.rkt"
         "core/estimator-contracts.rkt"
         "core/estimator.rkt"
         "core/hyperparameters.rkt"
         "core/input-contracts.rkt"
         "core/parameter-table.rkt"
         "core/query-contracts.rkt"
         "core/ranker.rkt"
         "core/training-contracts.rkt"
         (only-in "core/input.rkt" used-columns)
         (only-in "core/prediction-contracts.rkt" fitted/c)
         (only-in "core/row-values.rkt" label-columns)
         (only-in "foreign.rkt" booster?))

;; An argument is named after its keyword, as in main.rkt.
(define-syntax-parse-rule (params/c name:id table:table-of-parameters)
  (rename-contract
   (->i ()
        ((~@ table.keyword [table.argument (hyperparameter/c table 'table.key)]) ...
         #:params [|#:params| (estimator-params/c table)])
        [result (and/c hash-eq? immutable?)])
   'name))

(define-syntax-parse-rule (fit/c name:id table:table-of-parameters
                                 #:target target/c:expr
                                 #:eval-target target-problem:expr
                                 (~optional (~seq #:text? text?:boolean) #:defaults ([text? #'#f]))
                                 (~optional (~seq #:early-stopping early-stopping/c:expr)
                                            #:defaults ([early-stopping/c
                                                         #'(or/c #f exact-positive-integer?)]))
                                 (~optional (~seq #:queries
                                                  (group:id qid:id eval-group:id eval-qid:id)
                                                  #:objective objective-argument:id))
                                 #:result result/c:expr)
  #:with (query ...) #'(~? (qid) ())
  #:with labels #'(label-columns y X #:text? text?)
  #:with used #'(used-columns #:labels labels |#:sample-weight| query ...)
  #:with named #'`(("y" . ,labels)
                   ("#:sample-weight" . ,|#:sample-weight|) ("#:qid" . ,query) ...)
  (rename-contract
   (->i ([X data/c]
         [y (X |#:ncol|) (target/c (data-source X |#:ncol|))])
        (#:ncol [|#:ncol| (X) (ncol/c X)]
         #:columns [|#:columns| (X) (columns/c X)]
         #:missing [|#:missing| missing/c]
         #:categorical [|#:categorical| (X |#:columns|) (categorical/c X |#:columns|)]
         #:unseen-category [|#:unseen-category| unseen-category/c]
         (~? (~@ #:group
                 [group (X |#:ncol| objective-argument |#:params|)
                        (group/c (data-source X |#:ncol|)
                                 #:objective
                                 (hyperparameter-of table 'objective |#:params|
                                                    objective-argument))]
                 #:qid [qid (X |#:ncol|) (row-values/c (data-source X |#:ncol|) #:ids? #t)]))
         #:sample-weight
         [|#:sample-weight| (X |#:ncol| (~? (~@ group qid |#:params|)))
                            (~? (weights/c (data-source X |#:ncol|)
                                           #:group group #:qid qid #:groups 'unknown
                                           #:booster (hyperparameter-of table 'booster |#:params|))
                                (row-values/c (data-source X |#:ncol|)))]
         #:eval-set
         [|#:eval-set| (X y |#:ncol| |#:columns| |#:sample-weight| query ...)
                       (eval-set/c target-problem (data-source X |#:ncol| |#:columns|) used
                                   #:labels-per-row (labels-per-row X y #:text? text?)
                                   #:text? (and text? (evaluation-text? y X)))]
         (~? (~@ #:eval-group
                 [eval-group (X y |#:ncol| |#:columns| |#:sample-weight| |#:eval-set| query ...)
                             (eval-group/c |#:eval-set| (data-source X |#:ncol| |#:columns|) used)]
                 #:eval-qid
                 [eval-qid (X y |#:ncol| |#:columns| |#:sample-weight| |#:eval-set| query ...)
                           (eval-qid/c |#:eval-set| (data-source X |#:ncol| |#:columns|) used)]))
         #:sample-weight-eval-set
         [|#:sample-weight-eval-set|
          (X y |#:ncol| |#:columns| |#:sample-weight| |#:eval-set| query ...
             (~? (~@ eval-group eval-qid)))
          (eval-weights/c |#:eval-set| (data-source X |#:ncol| |#:columns|) used
                          (~? (~@ #:group eval-group #:qid eval-qid #:groups 'unknown)))]
         #:eval-metric [|#:eval-metric| eval-metric/c]
         #:early-stopping-rounds [|#:early-stopping-rounds| early-stopping/c]
         #:verbose-eval [|#:verbose-eval| (or/c boolean? exact-positive-integer?)]
         (~@ table.keyword [table.argument (hyperparameter/c table 'table.key)]) ...
         #:params [|#:params| (estimator-params/c table)])
        #:pre/desc (X y |#:ncol| |#:columns| |#:sample-weight| (~? (~@ group qid)))
        (input-agrees (data-source X |#:ncol| |#:columns|)
                      #:named named
                      (~? (~@ #:group group #:qid qid)))
        (~? (~@ #:pre/desc (group qid)
                (has-queries group qid)
                #:pre/desc (|#:eval-set| eval-group eval-qid)
                (eval-queries-agree |#:eval-set| eval-group eval-qid)))
        #:pre/desc (X y |#:categorical| |#:sample-weight| query ...)
        (categorical-agrees |#:categorical| named)
        #:pre/desc (|#:early-stopping-rounds| |#:eval-set|)
        (needs-evals "#:early-stopping-rounds" |#:early-stopping-rounds| |#:eval-set|
                     "an #:eval-set")
        [result result/c])
   'name))

(define-syntax-parse-rule (predict/c name:id
                                     #:result result?:id
                                     #:n-features-in n-features-in:id
                                     (~optional (~seq #:queries (group:id qid:id)))
                                     #:output output/c:expr)
  (rename-contract
   (->i ([result result?] [X (result) (prediction-data/c (n-features-in result))])
        ((~? (~@ #:group [group (result X) (group/c (data-source X (n-features-in result)))]
                 #:qid [qid (result X)
                            (row-values/c (data-source X (n-features-in result)) #:ids? #t)]))
         #:unseen-category [|#:unseen-category| unseen-category/c])
        (~? (~@ #:pre/desc (result X group qid)
                (input-agrees (data-source X (n-features-in result))
                              #:named `(("#:qid" . ,qid))
                              #:group group
                              #:qid qid)))
        [_ output/c])
   'name))

(define importances/c (listof (or/c flonum? (listof flonum?))))
(define class-label/c (flat-named-contract 'class-label/c label?))
(define class-labels/c (or/c class-label/c (non-empty-listof class-label/c)))

(provide
 xgb-classifier-result?
 xgb-ranker-result?
 xgb-regressor-result?
 (contract-out
  [xgb-regressor-fit
   (fit/c xgb-regressor-fit regressor-parameters
          #:target regression-target/c
          #:eval-target number-target-problem
          #:result xgb-regressor-result?)]
  [xgb-regressor-params (params/c xgb-regressor-params regressor-parameters)]
  [xgb-regressor-predict
   (predict/c xgb-regressor-predict
              #:result xgb-regressor-result?
              #:n-features-in xgb-regressor-result-n-features-in
              #:output list?)]
  [xgb-regressor-result-booster (-> xgb-regressor-result? booster?)]
  [xgb-regressor-result-n-features-in (-> xgb-regressor-result? exact-positive-integer?)]
  [xgb-regressor-result-feature-importances (-> xgb-regressor-result? importances/c)]
  [booster->xgb-regressor-result
   (-> (fitted/c 'booster->xgb-regressor-result) xgb-regressor-result?)]
  [xgb-classifier-fit
   (fit/c xgb-classifier-fit classifier-parameters
          #:target classification-target/c
          #:eval-target class-target-problem
          #:text? #t
          #:result xgb-classifier-result?)]
  [xgb-classifier-params (params/c xgb-classifier-params classifier-parameters)]
  [xgb-classifier-predict
   (predict/c xgb-classifier-predict
              #:result xgb-classifier-result?
              #:n-features-in xgb-classifier-result-n-features-in
              #:output (listof class-labels/c))]
  [xgb-classifier-predict-proba
   (predict/c xgb-classifier-predict-proba
              #:result xgb-classifier-result?
              #:n-features-in xgb-classifier-result-n-features-in
              #:output (listof (listof flonum?)))]
  [xgb-classifier-result-booster (-> xgb-classifier-result? booster?)]
  [xgb-classifier-result-classes (-> xgb-classifier-result? (listof class-label/c))]
  [xgb-classifier-result-n-features-in (-> xgb-classifier-result? exact-positive-integer?)]
  [xgb-classifier-result-feature-importances (-> xgb-classifier-result? importances/c)]
  [booster->xgb-classifier-result
   (-> (fitted/c 'booster->xgb-classifier-result) xgb-classifier-result?)]
  [xgb-ranker-fit
   (fit/c xgb-ranker-fit ranker-parameters
          #:target ranking-target/c
          #:eval-target relevance-problem
          #:queries (|#:group| |#:qid| |#:eval-group| |#:eval-qid|)
          #:objective |#:objective|
          #:result xgb-ranker-result?)]
  [xgb-ranker-params (params/c xgb-ranker-params ranker-parameters)]
  [xgb-ranker-predict
   (predict/c xgb-ranker-predict
              #:result xgb-ranker-result?
              #:n-features-in xgb-ranker-result-n-features-in
              #:queries (|#:group| |#:qid|)
              #:output list?)]
  [xgb-ranker-result-booster (-> xgb-ranker-result? booster?)]
  [xgb-ranker-result-n-features-in (-> xgb-ranker-result? exact-positive-integer?)]
  [xgb-ranker-result-feature-importances (-> xgb-ranker-result? importances/c)]
  [booster->xgb-ranker-result
   (-> (fitted/c 'booster->xgb-ranker-result) xgb-ranker-result?)]
  [xgb-rf-regressor-fit
   (fit/c xgb-rf-regressor-fit forest-regressor-parameters
          #:target regression-target/c
          #:eval-target number-target-problem
          #:early-stopping forest-early-stopping/c
          #:result xgb-regressor-result?)]
  [xgb-rf-regressor-params (params/c xgb-rf-regressor-params forest-regressor-parameters)]
  [xgb-rf-classifier-fit
   (fit/c xgb-rf-classifier-fit forest-classifier-parameters
          #:target classification-target/c
          #:eval-target class-target-problem
          #:text? #t
          #:early-stopping forest-early-stopping/c
          #:result xgb-classifier-result?)]
  [xgb-rf-classifier-params (params/c xgb-rf-classifier-params forest-classifier-parameters)]))
