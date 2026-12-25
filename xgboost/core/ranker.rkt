#lang racket/base

(require (only-in ffi/vector u32vector->list)
         (only-in racket/list group-by split-at)
         (only-in racket/match match)
         (only-in "booster.rkt" booster-objective)
         (only-in "estimator-attribute.rkt" estimator)
         (only-in "estimator.rkt"
                  ->result
                  define-fit
                  estimator-result
                  estimator-result-booster
                  estimator-result-feature-importances
                  estimator-result-n-features-in
                  features-text
                  predict-with
                  saved-estimator)
         (only-in "hyperparameters.rkt" ranker-parameters ranking-objective?)
         (only-in "input.rkt" row-values->u32vector subject used-columns)
         (only-in "parameter-table.rkt" define-with-parameters))

(provide (rename-out [estimator-result-booster xgb-ranker-result-booster] ;; noqa
                     [estimator-result-feature-importances ;; noqa
                      xgb-ranker-result-feature-importances]
                     [estimator-result-n-features-in xgb-ranker-result-n-features-in]) ;; noqa
         booster->xgb-ranker-result
         xgb-ranker-fit
         xgb-ranker-params ;; noqa
         xgb-ranker-predict
         xgb-ranker-result?)

(struct xgb-ranker-result estimator-result ()
  #:property prop:custom-write
  (lambda (result port _mode)
    (fprintf port "#<xgb-ranker-result: ~a>" (features-text result))))

(define-with-parameters ranker-parameters (xgb-ranker-params) hyperparameters
  hyperparameters)

(define-fit xgb-ranker-fit ranker-parameters
  #:kind ranker
  #:result xgb-ranker-result
  #:verbose-eval #f
  #:options (#:group [group #f] #:qid [qid #f] #:eval-group [eval-group #f] #:eval-qid [eval-qid #f]))

;; The number of rows of each query, or #f where the queries are not given.
(define (query-sizes who X group qid)
  (define (read-numbers keyword values #:nondecreasing? [nondecreasing? #f])
    (u32vector->list (row-values->u32vector (subject who keyword '()) values X
                                            #:nondecreasing? nondecreasing?)))
  (cond
    [group (read-numbers "#:group" group)]
    [qid (map length (group-by values (read-numbers "#:qid" qid #:nondecreasing? #t)))]
    [else #f]))

(define (divide scores sizes)
  (match sizes
    ['() '()]
    [(cons size others)
     (define-values (query rest) (split-at scores size))
     (cons query (divide rest others))]))

(define (xgb-ranker-predict result X
                            #:group [group #f]
                            #:qid [qid #f]
                            #:unseen-category [unseen-category 'error])
  (define who 'xgb-ranker-predict)
  (define sizes (query-sizes who X group qid))
  (define scores
    (predict-with result X unseen-category #:who who #:used (used-columns qid)))
  (if sizes (divide scores sizes) scores))

(define (booster->xgb-ranker-result b)
  (define who 'booster->xgb-ranker-result)
  (define own (saved-estimator who 'ranker b))
  (define objective (booster-objective b #:who who))
  (unless (ranking-objective? objective)
    (raise-arguments-error who "the model is not a ranker" "objective" objective))
  (->result xgb-ranker-result who b (or own (estimator 'ranker +nan.0 #f))))
