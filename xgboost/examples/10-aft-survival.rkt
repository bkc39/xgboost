#lang scribble/lp2

@(require (for-label (only-in polars read-csv ref series->list)
                     racket/base
                     racket/list
                     racket/match
                     xgboost))

@section[#:tag "ex-aft-survival"]{Survival times}

@margin-note{Source: @filepath{xgboost/examples/10-aft-survival.rkt}}

When a study ends, some patients are still alive. Their survival time is
@deftech{right-censored}: only a lower bound is known. A file of this package has 137
veterans with lung cancer, the @tt{time} in days that each was observed, and a @tt{status} of 1
if that ended with a death (J. Kalbfleisch and R. Prentice, @italic{The Statistical Analysis of
Failure Time Data}, 1980, from the R package @tt{survival}, under LGPL 2 or later).

The objective @racket["survival:aft"] takes an interval for each patient instead of a label.
Both ends are the day of the death, or the upper end is infinite. Every fourth patient is kept
for the test:

@chunk[<*>
(require (only-in polars read-csv ref series->list)
         racket/list
         racket/match
         xgboost)

(provide able median-time model weak)

(define veterans
  (read-csv (collection-file-path "veteran.csv" "xgboost" "private" "data")))
(define (cells name)
  (series->list (ref veterans name)))

(define patients
  (dmatrix veterans
           #:columns '("trt" "celltype" "karno" "diagtime" "age" "prior")
           #:categorical '("celltype")
           #:label-lower-bound "time"
           #:label-upper-bound
           (map (lambda (time status) (if (= status 1) time +inf.0))
                (cells "time")
                (cells "status"))))

(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 4)))
             (range (dmatrix-rows patients))))
(define dtest (dmatrix-slice patients test-rows))]

The parameters are the assumed distribution of the logarithm of the time, and its scale. The
score is @tt{aft-nloglik}, and less is better:

@chunk[<*>
(define model
  (train (dmatrix-slice patients training-rows)
         #:objective "survival:aft"
         #:params '((aft_loss_distribution . "normal")
                    (aft_loss_distribution_scale . 1.2))
         #:rounds 100
         #:max-depth 2
         #:eta 0.05
         #:evals (list (cons "test" dtest))
         #:verbose-eval 25))]

The predictions are times in days. The Karnofsky score @tt{karno} is lower the more help a
patient needs. For scores of 60 and more, the median of the predicted times is more than twice
that of the others:

@chunk[<*>
(define karno (list->vector (cells "karno")))
(define-values (able weak)
  (partition (match-lambda [(cons score _) (>= score 60)])
             (map cons
                  (map (lambda (row) (vector-ref karno row)) test-rows)
                  (predict model dtest))))

(define (median-time group)
  (define times (sort (map cdr group) <))
  (list-ref times (quotient (length times) 2)))

(printf "days, for a score of 60 or more: ~a\n" (median-time able))
(printf "days, for a lower score: ~a\n" (median-time weak))]
