#lang racket/base

;; The contracts of the estimators' input. A target is `y`: the numbers of a regressor,
;; or the labels of a classifier.

(require (only-in racket/format ~a ~s)
         (only-in racket/match match-define match-lambda)
         (only-in "classes.rkt" classes-problem label-cells labels->classes labels-problem)
         (only-in "evaluation.rkt" evaluation-set-name)
         (only-in "input-contracts.rkt"
                  data-problem
                  data-source
                  explained
                  feature-count
                  flat-problem
                  given
                  row-values-problem
                  source-X
                  source-names)
         (only-in "input.rkt" counted named-data?)
         (only-in "parameter-table.rkt" hyperparameters-problem))

(provide classification-target/c
         estimator-params/c
         eval-set/c
         eval-weights/c
         label-target-problem
         number-target-problem
         prediction-data/c
         regression-target/c)

;; src: what `y` must fit, as `data-source` gives it. -> #f, or a sentence.
(define (number-target-problem src y)
  (row-values-problem src y #:optional? #f))

(define (label-target-problem src y)
  (or (row-values-problem src y #:optional? #f)
      (labels-problem (label-cells y (source-X src)))))

(define (regression-target/c src)
  (explained 'regression-target/c (lambda (y) (number-target-problem src y))))

(define (classification-target/c src)
  (define (problem y)
    (or (label-target-problem src y)
        (classes-problem (labels->classes (label-cells y (source-X src))))))
  (explained 'classification-target/c problem))

(define (set-problem i problem)
  (and problem (~a "evaluation set " (~s (evaluation-set-name i)) ": " problem)))

;; src: the training data; used: its columns that are not features.
(define (eval-set/c target-problem src used)
  (define features (feature-count src used))
  (define (pair-problem X y)
    (cond
      [(data-problem X)]
      [(and (named-data? X) (not (source-names src)))
       "it can be a table or a DataFrame only when X is one"]
      [(not features) #f]
      [else (or (flat-problem X features) (target-problem (data-source X features) y))]))
  (explained 'eval-set/c
             (match-lambda
               [(list (cons Xs ys) ...) ;; noqa
                (for/or ([X (in-list Xs)] [y (in-list ys)] [i (in-naturals)])
                  (set-problem i (pair-problem X y)))]
               [_ "expected a list of pairs (cons X y)"])))

(define (eval-weights/c eval-set src used)
  (define features (feature-count src used))
  (match-define (list (cons Xs _) ...) (or (given eval-set) '())) ;; noqa
  (define n (length Xs))
  (explained 'eval-weights/c
             (match-lambda
               [#f #f]
               [(? list? entries)
                #:when (= (length entries) n)
                (for/or ([X (in-list Xs)] [weights (in-list entries)] [i (in-naturals)])
                  (set-problem i (row-values-problem (data-source X features) weights)))]
               [(? list? entries)
                (~a (if (= n 1) "there is " "there are ")
                    (counted n "evaluation set" "evaluation sets")
                    ", but " (counted (length entries) "entry" "entries"))]
               [_ "expected a list of the weights of each evaluation set, or #f for one without"])))

(define (estimator-params/c table)
  (explained 'estimator-params/c (lambda (params) (hyperparameters-problem table params))))

(define (prediction-data/c features)
  (explained 'data/c (lambda (X) (or (data-problem X) (flat-problem X features)))))
