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
         "core/training-contracts.rkt"
         (only-in "core/input.rkt" used-columns)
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
                                 #:result result/c:expr)
  (rename-contract
   (->i ([X data/c]
         [y (X |#:ncol|) (target/c (data-source X |#:ncol|))])
        (#:ncol [|#:ncol| (X) (ncol/c X)]
         #:columns [|#:columns| (X) (columns/c X)]
         #:missing [|#:missing| missing/c]
         #:categorical [|#:categorical| (X |#:columns|) (categorical/c X |#:columns|)]
         #:unseen-category [|#:unseen-category| unseen-category/c]
         #:sample-weight [|#:sample-weight| (X |#:ncol|) (row-values/c (data-source X |#:ncol|))]
         #:eval-set
         [|#:eval-set| (X y |#:ncol| |#:columns| |#:sample-weight|)
                       (eval-set/c target-problem
                                   (data-source X |#:ncol| |#:columns|)
                                   (used-columns y |#:sample-weight|))]
         #:sample-weight-eval-set
         [|#:sample-weight-eval-set| (X y |#:ncol| |#:columns| |#:sample-weight| |#:eval-set|)
                                     (eval-weights/c |#:eval-set|
                                                     (data-source X |#:ncol| |#:columns|)
                                                     (used-columns y |#:sample-weight|))]
         #:eval-metric [|#:eval-metric| eval-metric/c]
         #:early-stopping-rounds [|#:early-stopping-rounds| (or/c #f exact-positive-integer?)]
         #:verbose-eval [|#:verbose-eval| (or/c boolean? exact-positive-integer?)]
         (~@ table.keyword [table.argument (hyperparameter/c table 'table.key)]) ...
         #:params [|#:params| (estimator-params/c table)])
        #:pre/desc (X y |#:ncol| |#:columns| |#:sample-weight|)
        (input-agrees (data-source X |#:ncol| |#:columns|)
                      #:named `(("y" . ,y) ("#:sample-weight" . ,|#:sample-weight|)))
        #:pre/desc (y |#:categorical| |#:sample-weight|)
        (categorical-agrees |#:categorical| `(("y" . ,y) ("#:sample-weight" . ,|#:sample-weight|)))
        #:pre/desc (|#:early-stopping-rounds| |#:eval-set|)
        (needs-evals "#:early-stopping-rounds" |#:early-stopping-rounds| |#:eval-set|
                     "an #:eval-set")
        [result result/c])
   'name))

(define-syntax-parse-rule (predict/c name:id
                                     #:result result?:id
                                     #:n-features-in n-features-in:id
                                     #:output output/c:expr)
  (rename-contract
   (->i ([result result?] [X (result) (prediction-data/c (n-features-in result))])
        (#:unseen-category [|#:unseen-category| unseen-category/c])
        [_ output/c])
   'name))

(define importances/c (listof (or/c flonum? (listof flonum?))))
(define class-label/c (flat-named-contract 'class-label/c label?))

(provide
 xgb-classifier-result?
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
  [booster->xgb-regressor-result (-> booster? xgb-regressor-result?)]
  [xgb-classifier-fit
   (fit/c xgb-classifier-fit classifier-parameters
          #:target classification-target/c
          #:eval-target label-target-problem
          #:result xgb-classifier-result?)]
  [xgb-classifier-params (params/c xgb-classifier-params classifier-parameters)]
  [xgb-classifier-predict
   (predict/c xgb-classifier-predict
              #:result xgb-classifier-result?
              #:n-features-in xgb-classifier-result-n-features-in
              #:output (listof class-label/c))]
  [xgb-classifier-predict-proba
   (predict/c xgb-classifier-predict-proba
              #:result xgb-classifier-result?
              #:n-features-in xgb-classifier-result-n-features-in
              #:output (listof (listof flonum?)))]
  [xgb-classifier-result-booster (-> xgb-classifier-result? booster?)]
  [xgb-classifier-result-classes (-> xgb-classifier-result? (listof class-label/c))]
  [xgb-classifier-result-n-features-in (-> xgb-classifier-result? exact-positive-integer?)]
  [xgb-classifier-result-feature-importances (-> xgb-classifier-result? importances/c)]
  [booster->xgb-classifier-result (-> booster? xgb-classifier-result?)]))
