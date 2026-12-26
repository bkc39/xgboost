#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/dict
                     racket/list
                     racket/match
                     threading
                     xgboost))

@section[#:tag '("ex-ranker" "ex-learning-to-rank" "ranking")]{Ranking}

@margin-note{Source: @filepath{xgboost/examples/36-ranker.rkt}}

A ranker learns to put the rows of a query in order, here the days of a month from the worst
air to the best. The table @racket['airquality] has the weather and the ozone of New York on
153 days of 1973 (R Core Team, from the R package @tt{datasets}, under GPL-2 or GPL-3). The
relevance of a day is a grade from 0 to 3, the number of limits that its ozone is above. Days
without a measured ozone are left out, and August is kept to test the ranker:

@chunk[<*>
(require datasets/core
         racket/dict
         racket/list
         racket/match
         threading
         xgboost)

(provide dtest model ndcg scores worst)

(define air (load-dataset-table 'airquality))

(define (cells name)
  (vector->list (dataset-table-column air name)))
(define (grade ozone)
  (count (lambda (limit) (> ozone limit)) '(20 40 80)))

(define days
  (for/list ([ozone (in-list (cells "ozone"))]
             [day (in-list (map list
                                (cells "month")
                                (cells "day")
                                (cells "solar-r")
                                (cells "wind")
                                (cells "temp")))]
             #:unless (dataset-missing? ozone))
    (cons (grade ozone) day)))

(define (days->table rows)
  (dataset-table '("grade" "month" "day" "sun" "wind" "temperature")
                 (apply map list rows)))

(define-values (august others)
  (partition (match-lambda [(list* _ month _) (= month 8)]) days))
(define test (days->table august))
(define training (days->table others))]

@subsection[#:tag '("ranking-queries" "Declaring_query_groups" "Training_a_ranker" "A_ranker_from_a_table")]{Queries}

The rows of one query are a @deftech{query group}, and must follow each other.
@racket[#:qid] names the column that says to which query a row belongs. That column is not a
feature, and @racket[#:columns] leaves out the day too:

@chunk[<*>
(define features '("sun" "wind" "temperature"))

(define fit
  (xgb-ranker-fit training "grade"
                  #:qid "month"
                  #:columns features
                  #:n-estimators 30
                  #:learning-rate 0.1
                  #:max-depth 3))]

Instead of @racket[#:qid], @racket[#:group] takes the number of rows of each query. An
evaluation set needs its own queries, in @racket[#:eval-qid] or @racket[#:eval-group], and
@racket[#:sample-weight] has a weight for each query, not for each row.

For @racket[train] and @racket[cv], the queries are in the DMatrix. The same ranker by
@racket[train], which also scores August after each round, is:

@chunk[<*>
(define (days->dmatrix table)
  (dmatrix table #:labels "grade" #:qid "month" #:columns features))
(define dtest (days->dmatrix test))

(define model
  (train (days->dmatrix training)
         #:objective "rank:ndcg"
         #:eval-metric "ndcg@5"
         #:evals (list (cons "august" dtest))
         #:rounds 30
         #:eta 0.1
         #:max-depth 3
         #:verbose-eval #f))]

The objective @racket["rank:ndcg"] cares most for the first places.
@racket["rank:pairwise"] treats all pairs of rows alike, and @racket["rank:map"] is for a
relevance of 0 or 1. @racket[cv] keeps the rows of a query in one fold.

@subsection[#:tag '("ranking-scores" "Predicting_and_scoring")]{Scores}

A score says nothing by itself. It is only to be compared with the others of its query. With
@racket[#:qid], there is a list of scores for each query, here for August only. These are its
five worst days by the model, each after its grade:

@chunk[<*>
(match-define (list scores) (xgb-ranker-predict fit test #:qid "month"))

(define worst
  (~> (map cons scores august) (sort > #:key car) (take 5) (map cdr _)))

(for ([day (in-list worst)])
  (match-define (list* grade _ day-of-month _) day)
  (printf "August ~a: grade ~a\n" day-of-month grade))]

The metric @tt{ndcg@"@"5} looks at the first five days of the order, and counts a day less the
later it comes. It is 1 for the best possible order:

@chunk[<*>
(define ndcg
  (~> model booster-eval-history (dict-ref "august") (dict-ref "ndcg@5") last))

(printf "ndcg@5: ~a\n" ndcg)]
