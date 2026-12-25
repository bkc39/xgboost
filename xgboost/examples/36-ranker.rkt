#lang scribble/lp2

@(require (for-label (only-in datasets/core dataset-missing load-dataset-table)
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag "ex-ranker"]{A ranker of days}

Which days of a month have the worst air? Each month of New York in 1973 is a query, and
@racket[xgb-ranker-fit] learns to put its days in order.

@chunk[<r36-require>
(require (only-in datasets/core
                  dataset-missing
                  dataset-table
                  dataset-table-column
                  load-dataset-table)
         racket/list
         racket/match
         threading
         xgboost)]

@chunk[<r36-provide>
(provide run-example)]

@bold{The data.} A day's grade, from 0 to 3, is the number of limits that its ozone is
above. Days without a measure of the ozone are left out, and so is the ozone itself. August
is held out:

@chunk[<r36-data>
  (define airquality (load-dataset-table 'airquality))
  (define (cells name)
    (vector->list (dataset-table-column airquality name)))
  (define (grade ozone)
    (count (lambda (limit) (> ozone limit)) '(20 40 80)))
  (define days
    (for/list ([ozone (in-list (cells "ozone"))]
               [measures (in-list (map list
                                       (cells "month")
                                       (cells "day")
                                       (cells "solar-r")
                                       (cells "wind")
                                       (cells "temp")))]
               #:unless (eq? ozone dataset-missing))
      (cons (grade ozone) measures)))
  (define (days->table some-days)
    (dataset-table '("grade" "month" "day" "sun" "wind" "temperature")
                   (apply map list some-days)))
  (define-values (august others)
    (partition (lambda (day) (= (second day) 8)) days))
  (define test (days->table august))]

@bold{Training.} The column @tt{month} says which days belong together. It is then not a
feature, and @racket[#:columns] leaves out the day too:

@chunk[<r36-train>
  (define fit
    (xgb-ranker-fit (days->table others) "grade"
                    #:qid "month"
                    #:columns '("sun" "wind" "temperature")
                    #:n-estimators 30
                    #:learning-rate 0.1
                    #:max-depth 3))]

@bold{Ranking.} With the queries, there is a list of scores for each. August is the only
one, and its day with the highest score comes first:

@chunk[<r36-predict>
  (match-define (list scores) (xgb-ranker-predict fit test #:qid "month"))
  (define ranked
    (~> scores (map cons _ august) (sort > #:key car) (map cdr _)))]

@bold{Scoring.} NDCG is 1 for the best order. It counts a day less the later it comes:

@chunk[<r36-ndcg>
  (define (gain order)
    (for/sum ([day (in-list order)] [place (in-naturals 2)])
      (/ (sub1 (expt 2 (first day))) (log place 2))))
  (define (ndcg order)
    (/ (gain order) (gain (sort order > #:key first))))]

@chunk[<r36-run>
(define (run-example)
  <r36-data>
  <r36-train>
  <r36-predict>
  <r36-ndcg>
  (hash 'worst-days (map third (take ranked 5))
        'grades (map first (take ranked 5))
        'ndcg (ndcg ranked)
        'ndcg-by-date (ndcg august)))]

@chunk[<*>
  <r36-require>
  <r36-provide>
  <r36-run>]
