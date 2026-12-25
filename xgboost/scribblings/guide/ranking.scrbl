#lang scribble/manual

@(require (for-label ffi/vector
                     racket/base
                     racket/contract
                     racket/list
                     "../../main.rkt"))

@title[#:tag "ranking"]{Learning to Rank}

This chapter is the Racket counterpart of XGBoost's
@hyperlink["https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html"]{Learning
to Rank} tutorial. Ranking (LambdaMART) differs from regression and
classification in one structural way: rows are partitioned into @deftech{query
groups}, and the model learns to order the documents @emph{within} each group
rather than to predict an absolute target.

@section{Declaring query groups}

A ranking DMatrix carries the usual features and per-row relevance
@racket[#:labels], plus a @emph{group} layout: how many consecutive rows belong
to each query. Give @racket[#:group] one row count per query (the rows must
already be laid out query-by-query):

@racketblock[
(require xgboost ffi/vector)

(code:comment "12 rows = three queries of four documents each")
(define dranking
  (dmatrix features #:ncol 3
           #:labels '(0 1 2 3   0 1 2 3   0 1 2 3)
           #:group '(4 4 4)))
]

If the data has a query id per row instead, pass it as @racket[#:qid]: a sequence
of non-decreasing integers, or the name of a column. In either case
@racket[#:weights] has one weight per query, not per row.

XGBoost stores the cumulative offsets internally; read them back with
@racket[dmatrix-group-ptr], which returns @racket['(0 4 8 12)] for the example
above (one more entry than the number of queries).

Relevance labels are typically small non-negative integers — graded relevance,
where a larger label means a more relevant document.

@section{Training a ranker}

Train with one of the @racket["rank:*"] objectives.
@racket["rank:ndcg"] (LambdaMART optimizing nDCG) is the usual default;
@racket["rank:pairwise"] optimizes the pairwise loss directly. Pass an
@racket["eval_metric"] such as @racket["ndcg@"] @racket[N] to watch ranking
quality during training:

@racketblock[
(define ranker
  (train dranking
         #:params '((objective   . "rank:ndcg")
                    (eval_metric . "ndcg@8"))
         #:max-depth 4 #:eta 0.1 #:verbosity 0 #:rounds 50))
]

@margin-note{@racket["rank:map"] optimizes mean average precision and therefore
requires @emph{binary} (0/1) relevance labels; graded labels raise an error.
@racket["rank:ndcg"] and @racket["rank:pairwise"] accept graded relevance.}

@racket[cv] keeps every query whole: a number of @racket[#:folds] divides the queries, not
the rows.

@section{Predicting and scoring}

@racket[predict] returns one score per row. The scores are only meaningful
@emph{relative to other documents in the same query}: sort each query's
documents by descending score to get the ranking.

@racketblock[
(define scores (predict ranker dranking))

(code:comment "rank the first query (rows 0–3) by descending score")
(define query-0 (for/list ([i (in-range 4)]) (list-ref scores i)))
]

To measure quality, compute a ranking metric such as nDCG per query and average
across queries. The @secref["ex-learning-to-rank"] example is a fully worked
version — synthesizing graded-relevance queries, training @racket["rank:ndcg"],
and asserting a high held-out nDCG.

@section{A ranker from a table}

@racket[xgb-ranker-fit] does all this from a table that has the relevance and the query of
each row as columns. Rows of a query are together, and the ids ascend:

@racketblock[
(define fit
  (xgb-ranker-fit table "relevance"
                  #:qid "query"
                  #:eval-set (list (cons other-table "relevance"))
                  #:eval-qid '("query")
                  #:early-stopping-rounds 10))
]

@racket[xgb-ranker-predict] gives one score per row, or with the queries a list of scores
for each. The place of the best document in each query is then:

@racketblock[
(for/list ([scores (in-list (xgb-ranker-predict fit new-table #:qid "query"))])
  (index-of scores (apply max scores)))
]

The @secref["ex-ranker"] example ranks the days of a month by the quality of their air.
