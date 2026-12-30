#lang racket/base

(require (only-in racket/format ~a ~s)
         (only-in racket/list make-list)
         (only-in racket/match match-define match-lambda)
         (only-in threading ~>)
         (only-in "classes.rkt"
                  classes-problem
                  label-cells
                  label-places
                  labels->classes
                  labels-problem)
         (only-in "evaluation.rkt" evaluation-set-name)
         (only-in "hyperparameters.rkt" no-early-stopping)
         (only-in "input-contracts.rkt"
                  data-problem
                  data-source
                  explained
                  feature-count
                  flat-problem
                  given
                  label-rows-problem
                  labels-per-row
                  row-values-problem
                  source-X
                  source-names)
         (only-in "input.rkt" counted named-data?)
         (only-in "parameter-table.rkt" hyperparameters-problem)
         (only-in "query-contracts.rkt" group-problem qid-problem query-count weights-problem)
         (only-in "row-values.rkt" label-columns))

(provide class-target-problem
         classification-target/c
         estimator-params/c
         eval-group/c
         eval-qid/c
         eval-set/c
         eval-weights/c
         forest-early-stopping/c
         number-target-problem
         prediction-data/c
         ranking-target/c
         regression-target/c
         relevance-problem)

(define (number-target-problem src y #:text? [_text? #f])
  (label-rows-problem src y #:optional? #f))

(define (relevance-problem src y #:text? [_text? #f])
  (or (row-values-problem src y #:optional? #f)
      (and (list? y)
           (label-columns y (source-X src))
           "expected a number for each row, or the name of one column")))

(define (class-target-problem src y #:text? [text? #t])
  (define X (source-X src))
  (or (label-rows-problem src y #:optional? #f #:text? text?)
      (labels-problem (label-cells y X #:text? text?) (label-places y X #:text? text?))))

(define (regression-target/c src)
  (explained 'regression-target/c (lambda (y) (number-target-problem src y))))

(define (ranking-target/c src)
  (explained 'ranking-target/c (lambda (y) (relevance-problem src y))))

(define (classification-target/c src)
  (define X (source-X src))
  (define (problem y)
    (or (class-target-problem src y)
        (~> (label-cells y X) labels->classes (classes-problem (label-places y X)))))
  (explained 'classification-target/c problem))

(define (set-problem i problem)
  (and problem (~a "evaluation set " (~s (evaluation-set-name i)) ": " problem)))

(define (eval-set/c target-problem src used #:labels-per-row per-row #:text? [text? #f])
  (define features (feature-count src used))
  (define (width-problem X y)
    (define own (labels-per-row X y #:text? text?))
    (and own
         per-row
         (not (= own per-row))
         (~a "y has " (counted own "label" "labels") " for each row, the training data " per-row)))
  (define (pair-problem X y)
    (cond
      [(data-problem X)]
      [(and (named-data? X) (not (source-names src)))
       "it can be a table or a DataFrame only when X is one"]
      [(not features) #f]
      [(flat-problem X features)]
      [else (or (target-problem (data-source X features) y #:text? text?) (width-problem X y))]))
  (explained 'eval-set/c
             (match-lambda
               [(list (cons Xs ys) ...) ;; noqa
                (for/or ([X (in-list Xs)] [y (in-list ys)] [i (in-naturals)])
                  (set-problem i (pair-problem X y)))]
               [_ "expected a list of pairs (cons X y)"])))

;; A list with an entry for each evaluation set. entry-problem: the source of the set's data,
;; the entry, and the set's own in each of `others`, or #f -> #f, or a sentence.
(define (per-set/c name entry-problem
                   #:eval-set eval-set
                   #:source src
                   #:used used
                   #:others [others '()]
                   #:expected expected)
  (define features (feature-count src used))
  (match-define (list (cons Xs _) ...) (or (given eval-set) '())) ;; noqa
  (define n (length Xs))
  (define other-lists
    (for/list ([entries (in-list others)])
      (or (given entries) (make-list n #f))))
  (explained name
             (match-lambda
               [#f #f]
               [(? list? entries)
                #:when (= (length entries) n)
                (for/or ([X (in-list Xs)]
                         [own (in-list (apply map list entries other-lists))]
                         [i (in-naturals)])
                  (set-problem i (apply entry-problem (data-source X features) own)))]
               [(? list? entries)
                (~a (if (= n 1) "there is " "there are ")
                    (counted n "evaluation set" "evaluation sets")
                    ", but " (counted (length entries) "entry" "entries"))]
               [_ (~a "expected a list of " expected)])))

;; groups: as in `weights/c`, for each set without a group and qid of its own.
(define (eval-weights/c eval-set src used #:group [group #f] #:qid [qid #f] #:groups [groups #f])
  (define (problem set-src weights set-group set-qid)
    (weights-problem set-src (query-count set-src set-group set-qid groups) weights))
  (per-set/c 'eval-weights/c problem
             #:eval-set eval-set
             #:source src
             #:used used
             #:others (list group qid)
             #:expected "the weights of each evaluation set, or #f for one without"))

(define (eval-group/c eval-set src used)
  (per-set/c 'eval-group/c group-problem
             #:eval-set eval-set
             #:source src
             #:used used
             #:expected "the group sizes of each evaluation set"))

(define (eval-qid/c eval-set src used)
  (per-set/c 'eval-qid/c qid-problem
             #:eval-set eval-set
             #:source src
             #:used used
             #:expected "the query ids of each evaluation set"))

(define forest-early-stopping/c
  (explained #f (lambda (rounds) (and rounds no-early-stopping))))

(define (estimator-params/c table)
  (explained 'estimator-params/c (lambda (params) (hyperparameters-problem table params))))

(define (prediction-data/c features)
  (explained 'data/c (lambda (X) (or (data-problem X) (flat-problem X features)))))
