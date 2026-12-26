#lang scribble/lp2

@(require (for-label (only-in polars read-csv)
                     racket/base
                     racket/list
                     racket/math
                     threading
                     xgboost))

@section[#:tag "ex-poisson-bikes"]{Counts over time}

@margin-note{Source: @filepath{xgboost/examples/09-poisson-bikes.rkt}}

The objective @racket["count:poisson"] is for counts, and never predicts less than 0. A
file of this package has the season, the weather and the number of rented bikes @tt{cnt} of
each day of 2011 and 2012 in Washington, D.C. (H. Fanaee-T, 2013, from the UCI
Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C5W894"]{doi:10.24432/C5W894}, under CC BY 4.0). To judge
a forecast, train on the earlier days and test on the later ones, here the last fifth:

@chunk[<*>
(require (only-in polars read-csv)
         racket/list
         racket/math
         threading
         xgboost)

(provide mean-rmse model-rmse predicted)

(define file
  (collection-file-path "bike-sharing-daily.csv" "xgboost" "private" "data"))
(define days (dmatrix (read-csv file) #:labels "cnt"))
(define-values (earlier later)
  (split-at (range (dmatrix-rows days)) 585))
(define dtrain (dmatrix-slice days earlier))
(define dtest (dmatrix-slice days later))

(define model
  (train dtrain
         #:objective "count:poisson"
         #:rounds 200
         #:max-depth 5
         #:eta 0.1))]

The error of the forecast is less than half that of the mean of the earlier days:

@chunk[<*>
(define rentals (dmatrix-label dtest))
(define (mean values)
  (/ (apply + values) (length values)))
(define (rmse predictions)
  (~> (map (compose1 sqr -) predictions rentals) mean sqrt))

(define predicted (predict model dtest))
(define model-rmse (rmse predicted))
(define mean-rmse
  (rmse (make-list (length rentals) (mean (dmatrix-label dtrain)))))

(printf "error of the model: ~a\n" model-rmse)
(printf "error of the mean: ~a\n" mean-rmse)]
