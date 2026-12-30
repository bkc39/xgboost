#lang racket/base

;; The contracts of quantile DMatrices, and of what does not take one.

(require (only-in racket/format ~a ~s)
         (only-in racket/match match)
         (only-in "../foreign.rkt" dmatrix-cols dmatrix?)
         (only-in "../foreign/structs.rkt" quantile-dmatrix?)
         (only-in "categories.rkt" types->codes)
         (only-in "dmatrix.rkt" dmatrix-feature-names dmatrix-feature-types)
         (only-in "input-contracts.rkt"
                  agrees
                  column-arguments
                  data-problem
                  explained
                  feature-count
                  given
                  source-features)
         (only-in "quantile.rkt" quantile-dmatrix-max-bin))

(provide kept-values/c
         max-bin/c
         ref-agrees
         sliceable-data/c)

(define largest-max-bin (sub1 (expt 2 31)))

(define (max-bin/c ref)
  (define expected (and (given ref) (quantile-dmatrix-max-bin ref)))
  (explained 'max-bin/c
             (lambda (max-bin)
               (cond
                 [(not max-bin) #f]
                 [(not (and (exact-integer? max-bin) (<= 2 max-bin largest-max-bin)))
                  (~a "expected an integer from 2 to " largest-max-bin)]
                 [(and expected (not (= max-bin expected)))
                  (~a max-bin " bins, but #:ref has " expected)]
                 [else #f]))))

(define (kept-values-problem dm done)
  (and (quantile-dmatrix? dm)
       (~a "a quantile DMatrix has bins in place of its values, and cannot be " done)))

(define (kept-values/c done)
  (explained '(and/c dmatrix? (not/c quantile-dmatrix?))
             (lambda (dm)
               (if (dmatrix? dm) (kept-values-problem dm done) "expected: dmatrix?"))))

(define sliceable-data/c
  (explained '(or/c (and/c dmatrix? (not/c quantile-dmatrix?)) data/c)
             (lambda (X) (if (dmatrix? X) (kept-values-problem X "sliced") (data-problem X)))))

;; A precondition: #t, or a sentence. The data of `src` can have the bins of `ref`.
(define (ref-agrees src ref
                    #:named named
                    #:categorical [categorical #f]
                    #:feature-names [names #f]
                    #:feature-types [types #f])
  (define used (map car (column-arguments named)))
  (define expected-names (and (given ref) (dmatrix-feature-names ref)))
  (define own-names (or (given names) (source-features src used)))
  (define (width-problem)
    (define features (feature-count src used))
    (define expected (dmatrix-cols ref))
    (and (not (= features expected))
         (~a "the data has " features " features, and #:ref has " expected)))
  (define (names-problem)
    (and own-names
         (pair? expected-names)
         (not (equal? own-names expected-names))
         (~a "the features are " (~s own-names) ", and those of #:ref " (~s expected-names))))
  (define (types-problem)
    (define own (given types))
    (match (dmatrix-feature-types ref)
      [_ #:when (not own) #f]
      ['() #:when (null? (types->codes own)) #f]
      [expected
       (and (not (equal? own expected))
            (~a "#:feature-types is " (~s own) ", and #:ref has " (~s expected)))]))
  (agrees
   (and (given ref)
        (or (and (given categorical)
                 "#:ref has the categories, so #:categorical cannot be given")
            (width-problem)
            (names-problem)
            (types-problem)))))
