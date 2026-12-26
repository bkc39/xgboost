#lang scribble/lp2

@(require (for-label (only-in polars read-csv)
                     racket/base
                     racket/list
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
         xgboost)

(provide error error-of-mean predicted)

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
(define (rmse predictions)
  (define squares (map (lambda (p y) (expt (- p y) 2)) predictions rentals))
  (sqrt (/ (apply + squares) (length squares))))

(define predicted (predict model dtest))
(define mean (/ (apply + (dmatrix-label dtrain)) (dmatrix-rows dtrain)))
(define error (rmse predicted))
(define error-of-mean (rmse (make-list (length rentals) mean)))

(list error error-of-mean)]
