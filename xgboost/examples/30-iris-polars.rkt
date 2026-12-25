#lang scribble/lp2

@(require (for-label (except-in racket/base filter)
                     racket/sequence
                     xgboost
                     (only-in polars dataframe? filter join)))

@section[#:tag "ex-iris-polars"]{Iris with Polars}

This mirrors XGBoost's
@hyperlink["https://xgboost.readthedocs.io/en/release_3.2.0/get_started.html"]{Python
Getting Started}, but reads the data with @racketmodname[polars] and trains
straight off the @tech{DataFrame}: @racket[dmatrix], @racket[train], and
@racket[predict] all accept a Polars @racket[dataframe?].

The upstream snippet passes @racket["binary:logistic"] to an
@tt{XGBClassifier} on the three-class iris problem --- a quirk that happens to
work because scikit-learn relabels internally. We do the honest thing and use
@racket["multi:softprob"] with @racket[#:num-class] @racket[3], which yields a
per-row probability vector we @racket[argmax] into a class.

@chunk[<r30-require>
(require xgboost
         ;; `filter` clashes with racket/base, so we bring polars' in renamed.
         (only-in polars read-csv write-parquet read-parquet dataframe drop join
                  len ref series series->list (filter df-filter))
         (only-in racket/dict dict-ref)
         racket/file
         (only-in racket/list last make-list shuffle)
         racket/runtime-path
         racket/sequence)]

@chunk[<r30-provide>
(provide run-example)]

@bold{Setup.} The iris CSV ships next to this example; the four measurements are
the features and @tt{species} is the (string) target.

@chunk[<r30-setup>
  (define-runtime-path iris-csv "data/iris.csv")]

@bold{Helpers.} A reproducible random choice of the test rows, as a boolean mask,
and @racket["multi:softprob"] post-processing (flat probabilities to per-row
@racket[argmax] to accuracy).

@chunk[<r30-helpers>
  (define (random-mask n n-true seed)
    (define rng (vector->pseudo-random-generator (vector seed 1 2 3 4 5)))
    (parameterize ([current-pseudo-random-generator rng])
      (shuffle (append (make-list n-true #t) (make-list (- n n-true) #f)))))

  (define (argmax-class probs)
    (for/fold ([best 0] [bv (car probs)] #:result best)
              ([p (in-list probs)] [i (in-naturals)])
      (if (> p bv) (values i p) (values best bv))))

  ;; `predict` on a softprob booster returns one flat list of length 3*N; slice
  ;; it back into per-row probability triples and take the argmax class.
  (define (predict-classes bst df)
    (define probs (predict bst df #:columns (booster-feature-names bst)))
    (for/list ([row (in-slice 3 probs)]) (argmax-class row)))

  (define (accuracy preds labels)
    (/ (for/sum ([p (in-list preds)] [y (in-list labels)]) (if (= p y) 1 0))
       (length labels)))]

@bold{Load and split.} @racket[read-csv] returns a @racket[dataframe?];
XGBoost takes numbers, not the @tt{species} strings, so a @racket[join] with the
table of classes replaces them by a @tt{class} column. Then @racket[filter] parts
the rows by the mask.

@chunk[<r30-data>
  (define classes
    (dataframe
     (list (series '("Iris-setosa" "Iris-versicolor" "Iris-virginica") #:name "species")
           (series '(0 1 2) #:name "class"))))
  (define labelled (join (read-csv iris-csv) classes #:on '("species") #:how 'left))
  (define iris (drop labelled "species"))
  (define test-mask (random-mask (len iris) 30 42))
  (define test-df (df-filter iris (series test-mask)))
  (define train-df (df-filter iris (series (map not test-mask))))
  (define y-test (series->list (ref test-df "class")))]

@bold{Fit and predict.} @racket[train] and @racket[dmatrix] take the DataFrames
directly; @racket[#:labels] names the column of the targets. The other columns are
the features, and the booster remembers their names, which @racket[predict] uses to
select them from the test frame.

@chunk[<r30-fit>
  (define bst
    (train train-df
           #:labels "class"
           #:evals (list (cons "test" test-df))
           #:objective "multi:softprob"
           #:num-class 3
           #:max-depth 3
           #:eta 0.3
           #:verbosity 0
           #:verbose-eval #f
           #:rounds 20))
  (define test-scores (dict-ref (booster-eval-history bst) "test"))
  (define test-loss (last (dict-ref test-scores "mlogloss")))
  (define preds (predict-classes bst test-df))]

@bold{Parquet round-trip.} Writing the test frame to Parquet and reading it back
yields identical predictions --- a quick check that the columnar path is
lossless.

@chunk[<r30-parquet>
  (define parquet-path (make-temporary-file "iris-~a.parquet"))
  (write-parquet test-df parquet-path)
  (define preds-parquet (predict-classes bst (read-parquet parquet-path)))
  (delete-file parquet-path)]

@racket[run-example] returns the train/test sizes, the test accuracy, whether
the Parquet round-trip matched, and the last round's log loss on the test set. The
harness @filepath{test/30-iris-polars.rkt} prints a one-line summary and asserts
iris is classified comfortably.

@chunk[<r30-run>
(define (run-example)
  <r30-data>
  <r30-fit>
  <r30-parquet>
  (values (len train-df)
          (len test-df)
          (accuracy preds y-test)
          (equal? preds preds-parquet)
          test-loss))]

@chunk[<*>
  <r30-require>
  <r30-provide>
  <r30-setup>
  <r30-helpers>
  <r30-run>]
