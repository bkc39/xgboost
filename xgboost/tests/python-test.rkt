#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list f32vector-ref)
           (only-in racket/dict dict-keys dict-ref in-dict)
           (only-in racket/list first flatten last make-list remove-duplicates)
           (only-in racket/match match-define match-lambda)
           (only-in racket/port with-output-to-string)
           (only-in racket/string string-split)
           rackunit
           (only-in threading ~>)
           (only-in "../core/callback.rkt"
                    print-scores
                    training-callback-after-iteration
                    training-callback-after-training
                    training-callback-before-training)
           "../main.rkt"
           (only-in "categorical-table.rkt" columns->table)
           "python-fixture.rkt")

  ;; XGBoost warns that the boosters gblinear and dart are deprecated.
  (xgboost-set-global-config! "{\"verbosity\": 0}")

  (define (fit fixture evals rounds
               #:patience [patience #f]
               #:from [from #f]
               #:metric-fn [metric-fn #f]
               #:objective-fn [objective-fn #f]
               #:callbacks [callbacks '()]
               #:params [more-params '()])
    (~> evals
        (dict-ref "train")
        (train #:params (append (fixture-params fixture) more-params) #:rounds rounds #:evals evals
               #:early-stopping-rounds patience #:from from #:metric-fn metric-fn
               #:objective-fn objective-fn #:callbacks callbacks #:verbose-eval #f)))

  ;; '(("train" "rmse" 1.9 1.5 ...) ...), as the fixtures have it.
  (define (history->rows history)
    (for*/list ([(set metrics) (in-dict history)]
                [(metric scores) (in-dict metrics)])
      (list* set metric scores)))

  (define (rows->table rows)
    (for/list ([row (in-list rows)])
      (match-define (list* set metric scores) row)
      (cons (string-append set "-" metric) scores)))

  (define (score-table booster)
    (~> booster booster-eval-history history->rows rows->table))

  (define (mean numbers)
    (/ (apply + numbers) (length numbers)))

  (define (cross-validate fixture rounds
                          #:patience [patience #f]
                          #:metric-fn [metric-fn #f]
                          #:params [more-params '()])
    (define folds
      (for/list ([fold (in-list (fixture-ref fixture 'cv 'folds))])
        (cons (fixture-ref fold 'train) (fixture-ref fold 'test))))
    (~> fixture
        fixture->evals
        (dict-ref "train")
        (cv #:params (append (fixture-params fixture) more-params) #:rounds rounds #:folds folds
            #:early-stopping-rounds patience #:metric-fn metric-fn)))

  (define (table-rounds table)
    (match-define (cons (cons _key scores) _) table)
    (length scores))

  (define (check-scores name python racket)
    (for ([(key scores) (in-dict python)])
      (check-false (python-difference (string-append name " " key)
                                      scores
                                      (dict-ref racket key '())
                                      #:position "round")))
    (check-equal? (~> racket dict-keys (sort string<?))
                  (~> python dict-keys (sort string<?))))

  ;; The scores of `cv` with early stopping end at the best round.
  (define (check-stopped-cv name python result)
    (check-scores name python (cv-result-scores result))
    (check-equal? (cv-result-best-iteration result) (sub1 (table-rounds python))))

  (define (check-history name python racket)
    (define rows (history->rows racket))
    (define key (match-lambda [(list* set metric _scores) (list set metric)]))
    (check-equal? (map key rows) (map key python))
    (check-scores name (rows->table python) (rows->table rows)))

  ;; What `print-scores` writes for the scores of a fixture.
  (define (printed-lines history period)
    (define printing (print-scores period))
    (match-define (cons (list* _set _metric scores) _) history)
    (~> (with-output-to-string
          (λ ()
            ((training-callback-before-training printing) #f)
            (for ([round (in-range (length scores))])
              (define by-set
                (for/list ([set (in-list '("train" "eval"))])
                  (cons set
                        (for/list ([row (in-list history)] #:when (equal? (first row) set))
                          (match-define (list* _ metric scores) row)
                          (cons metric (list-ref scores round))))))
              ((training-callback-after-iteration printing) #f round by-set))
            ((training-callback-after-training printing) #f)))
        (string-split "\n")))

  ;; The scores, and the predictions for "eval", of the training in `field`.
  (define (check-trained name fixture field booster evals)
    (check-history name (fixture-ref fixture field 'history) (booster-eval-history booster))
    (check-false (python-difference (string-append name " eval")
                                    (fixture-ref fixture field 'predictions 'eval)
                                    (flatten (predict booster (dict-ref evals "eval"))))))

  (define (check-best name fixture field booster)
    (check-equal? (booster-best-iteration booster) (fixture-value fixture field 'best-iteration))
    (check-false (python-difference (string-append name " best score")
                                    (fixture-ref fixture field 'best-score)
                                    (list (booster-best-score booster)))))

  (define (python-booster iteration score)
    (define b (booster))
    (booster-set-attr! b "best_iteration" iteration)
    (booster-set-attr! b "best_score" score)
    b)

  (define (check-continued name fixture field params)
    (define what (format "~a ~a" name field))
    (define evals (fixture->evals fixture))
    (define earlier
      (fit fixture evals (fixture-value fixture field 'earlier-rounds) #:params params))
    (for ([from (in-list (list earlier (booster->model-bytes earlier)))])
      (define booster
        (fit fixture evals (fixture-value fixture field 'rounds)
             #:from from
             #:params params
             #:patience (fixture-value fixture field 'patience)))
      (check-trained what fixture field booster evals)
      (check-best what fixture field booster)))

  (define (check-fixture name)
    (define fixture (read-fixture name))

    (test-case (string-append name ": the fixture is of the XGBoost under test")
      (check-equal? (fixture-value fixture 'case) name)
      (check-equal? (fixture-value fixture 'xgboost) (xgboost-version)))

    (test-case (string-append name ": training and scores equal Python's")
      (define evals (fixture->evals fixture))
      (define booster (fit fixture evals (fixture-value fixture 'training 'rounds)))
      (for ([(set matrix) (in-dict evals)])
        (check-false (python-difference
                      (string-append name " " set)
                      (fixture-ref fixture 'training 'predictions (string->symbol set))
                      (flatten (predict booster matrix)))))
      (check-history name (fixture-ref fixture 'training 'history) (booster-eval-history booster)))

    (test-case (string-append name ": printed scores are Python's")
      (match-define (cons period lines) (fixture-ref fixture 'training 'printed))
      (check-equal? (printed-lines (fixture-ref fixture 'training 'history) period) lines))

    (test-case (string-append name ": early stopping's results equal Python's")
      (define evals (fixture->evals fixture))
      (define deval (dict-ref evals "eval"))
      (define (stopping . path)
        (apply fixture-ref fixture 'early-stopping path))
      (define booster
        (fit fixture evals (first (stopping 'rounds)) #:patience (first (stopping 'patience))))
      (check-history (string-append name " with early stopping")
                     (stopping 'history)
                     (booster-eval-history booster))
      (check-equal? (list (booster-best-iteration booster)) (stopping 'best-iteration))
      (check-false (python-difference (string-append name " best score")
                                      (stopping 'best-score)
                                      (list (booster-best-score booster))))
      (check-false (python-difference (string-append name " eval at the best iteration")
                                      (stopping 'predictions 'eval-best-iteration)
                                      (flatten (predict booster deval #:iteration-range 'best))))
      (check-false (python-difference (string-append name " eval after all rounds")
                                      (stopping 'predictions 'eval-all-rounds)
                                      (flatten (predict booster deval)))))

    (test-case (string-append name ": the best round's attributes are Python's")
      (define attributes (fixture-ref fixture 'early-stopping 'attributes))
      (match-define (list (list "best_iteration" iteration) (list "best_score" score)) attributes)
      (define evals (fixture->evals fixture))
      (define stopped
        (fit fixture evals (fixture-value fixture 'early-stopping 'rounds)
             #:patience (fixture-value fixture 'early-stopping 'patience)))
      (check-equal? (sort (booster-attr-names stopped) string<?) (map first attributes))
      (check-equal? (booster-attr stopped "best_iteration") iteration)
      (check-equal? (number->string (booster-best-score stopped)) (booster-attr stopped "best_score"))
      (define read-back (python-booster iteration score))
      (check-equal? (booster-best-iteration read-back) (string->number iteration))
      (check-equal? (list (booster-best-score read-back))
                    (fixture-ref fixture 'early-stopping 'best-score)))

    (test-case (string-append name ": continuing with early stopping equals Python's")
      (check-continued name fixture 'continued '()))

    (test-case (string-append name ": cross-validation scores equal Python's")
      (define python (fixture-ref fixture 'cv 'scores))
      (define racket
        (cv-result-scores (cross-validate fixture (fixture-value fixture 'cv 'rounds))))
      (check-scores (string-append name " cv") python racket)
      (check-equal? (dict-keys racket) (dict-keys python))
      (check-stopped-cv (string-append name " cv with early stopping")
                        (fixture-ref fixture 'cv 'early-stopping 'scores)
                        (cross-validate fixture (fixture-value fixture 'cv 'early-stopping 'rounds)
                                        #:patience
                                        (fixture-value fixture 'cv 'early-stopping 'patience)))))

  (for-each check-fixture fixture-names)

  (define (label-errors predictions dm)
    (define errors
      (for/list ([prediction (in-list (f32vector->list predictions))]
                 [label (in-list (flatten (dmatrix-label dm)))])
        (abs (- prediction label))))
    (list (cons "brier" (mean (map (λ (error) (* error error)) errors)))
          (cons "worst" (apply max errors))))

  (test-case "two custom metrics give Python's scores and stop where it does"
    (for ([name (in-list '("regression" "binary" "two-targets"))])
      (define fixture (read-fixture name))
      (define what (string-append name " with custom metrics"))
      (define booster
        (fit fixture (fixture->evals fixture) (fixture-value fixture 'custom-metric 'rounds)
             #:patience (fixture-value fixture 'custom-metric 'patience)
             #:metric-fn label-errors))
      (check-history what (fixture-ref fixture 'custom-metric 'history)
                     (booster-eval-history booster))
      (check-best what fixture 'custom-metric booster)))

  (test-case "cross-validation with two custom metrics gives Python's scores"
    (define fixture (read-fixture "regression"))
    (check-stopped-cv "regression cv with custom metrics"
                      (fixture-ref fixture 'cv-custom-metric 'scores)
                      (cross-validate fixture (fixture-value fixture 'cv-custom-metric 'rounds)
                                      #:patience (fixture-value fixture 'cv-custom-metric 'patience)
                                      #:metric-fn label-errors)))

  (test-case "folds draw their sampled rows in turn, as Python's do"
    (define fixture (read-fixture "regression"))
    (define result
      (cross-validate fixture (fixture-value fixture 'cv-sampled 'rounds)
                      #:params (fixture-params (fixture-ref fixture 'cv-sampled))))
    (check-scores "regression cv with sampled rows"
                  (fixture-ref fixture 'cv-sampled 'scores)
                  (cv-result-scores result)))

  (test-case "ranking data is divided by query, as Python divides it"
    (define fixture (read-fixture "other/ranking"))
    (define data
      (dmatrix (fixture-ref fixture 'rows)
               #:labels (fixture-ref fixture 'labels)
               #:group (fixture-ref fixture 'sizes)))
    (check-equal? (fixture-value fixture 'xgboost) (xgboost-version))
    (check-true (> (length (remove-duplicates (fixture-ref fixture 'sizes))) 5))
    (define (scored . path)
      (define (value field)
        (~> (apply fixture-ref fixture path) (fixture-value field)))
      (cv data #:params (fixture-params fixture) #:rounds (value 'rounds)
          #:folds (fixture-value fixture 'folds) #:shuffle? #f
          #:early-stopping-rounds (and (pair? path) (value 'patience))))
    (check-scores "ranking cv" (fixture-ref fixture 'scores) (cv-result-scores (scored)))
    (check-stopped-cv "ranking cv with early stopping"
                      (fixture-ref fixture 'early-stopping 'scores)
                      (scored 'early-stopping)))

  (define (margin-range margins _dm)
    (define all (f32vector->list margins))
    (list (cons "lowest" (apply min all)) (cons "highest" (apply max all))))

  (test-case "with a custom objective the metric gets the margins that Python's gets"
    (define fixture (read-fixture "binary"))
    (define evals (fixture->evals fixture))
    (define booster
      (fit fixture evals (fixture-value fixture 'custom-objective 'rounds)
           #:objective-fn logistic-loss #:metric-fn margin-range))
    (check-trained "binary with a custom objective" fixture 'custom-objective booster evals))

  (test-case "a custom objective of two targets gives Python's scores and predictions"
    (define fixture (read-fixture "two-targets"))
    (define evals (fixture->evals fixture))
    (define (squared-error margins dm)
      (for*/lists (_gradient _hessian)
                  ([(labels row) (in-indexed (dmatrix-label dm))]
                   [weight (in-value (list-ref (dmatrix-weight dm) row))]
                   [(label target) (in-indexed labels)])
        (define margin (f32vector-ref margins (+ (* 2 row) target)))
        (values (* weight (- margin label)) weight)))
    (define booster
      (fit fixture evals (fixture-value fixture 'custom-objective 'rounds)
           #:objective-fn squared-error #:metric-fn margin-range))
    (check-trained "two targets with a custom objective" fixture 'custom-objective booster evals))

  (test-case "a dart round of several classes drops trees once, as Python's does"
    (define fixture (read-fixture "multiclass-softprob"))
    (define evals (fixture->evals fixture))
    (define booster
      (fit fixture evals (fixture-value fixture 'dart-objective 'rounds)
           #:objective-fn softmax-loss
           #:params (fixture-params (fixture-ref fixture 'dart-objective))))
    (check-trained "softprob with dart" fixture 'dart-objective booster evals))

  (test-case "scheduled learning rates give Python's scores and predictions"
    (define fixture (read-fixture "regression"))
    (define evals (fixture->evals fixture))
    (define rates (fixture-ref fixture 'learning-rates 'rates))
    (define booster
      (fit fixture evals (length rates) #:callbacks (list (learning-rate-scheduler rates))))
    (check-trained "regression with learning rates" fixture 'learning-rates booster evals))

  (test-case "continuing on sampled rows draws those that Python draws"
    (define fixture (read-fixture "regression"))
    (check-continued "regression" fixture 'continued-sampled
                     (fixture-params (fixture-ref fixture 'continued-sampled))))

  (test-case "an input has missing values"
    (define (missing? fixture set)
      (for*/or ([row (in-list (fixture-ref fixture set 'rows))]
                [value (in-list row)])
        (eqv? value +nan.0)))
    (check-true (for*/and ([name (in-list '("regression" "binary"))]
                           [set (in-list '(train eval))])
                  (missing? (read-fixture name) set))))

  ;; The fields of a set that has none for `key` are `default`.
  (define (set-ref fixture set key [default #f])
    (dict-ref (fixture-ref fixture set) key default))

  (define (fixture->bins fixture set #:ref [ref #f])
    (define columns (set-ref fixture set 'columns))
    (quantile-dmatrix (if columns (columns->table columns) (fixture-ref fixture set 'rows))
                      #:labels (fixture-ref fixture set 'labels)
                      #:weights (fixture-weights fixture set)
                      #:group (set-ref fixture set 'sizes)
                      #:categorical (and columns (not ref) #t)
                      #:max-bin (dict-ref (fixture-params fixture) "max_bin")
                      #:ref ref))

  (test-case "quantile DMatrices have Python's bins, and give its scores and predictions"
    (check-equal? quantile-fixture-names '("binary" "categorical" "ranking" "weighted"))
    (for ([name (in-list quantile-fixture-names)])
      (define fixture (read-quantile-fixture name))
      (define dtrain (fixture->bins fixture 'train))
      (define deval (fixture->bins fixture 'eval #:ref dtrain))
      (define-values (starts cuts) (dmatrix-quantile-cut dtrain))
      (check-equal? starts (fixture-ref fixture 'cuts 'starts))
      (check-false (python-difference (string-append name " cuts")
                                      (fixture-ref fixture 'cuts 'values)
                                      (f32vector->list cuts)
                                      #:position "cut"))
      (define booster
        (fit fixture (list (cons "train" dtrain) (cons "eval" deval))
             (fixture-value fixture 'rounds)))
      (check-scores name (~> fixture (fixture-ref 'scores) rows->table) (score-table booster))
      (for ([set (in-list '(train eval))]
            [dm (in-list (list dtrain deval))])
        (check-false (python-difference (format "~a ~a" name set)
                                        (fixture-ref fixture 'predictions set)
                                        (predict booster dm))))))

  (test-case "scores without the weights of either set are not Python's"
    (define fixture (read-fixture "binary"))
    (define python (~> fixture (fixture-ref 'training 'history) rows->table))
    (for ([set (in-list '("train" "eval"))])
      (define evals (fixture->evals fixture))
      (define matrix (dict-ref evals set))
      (dmatrix-set-weight! matrix (make-list (dmatrix-rows matrix) 1.0))
      (define scores (score-table (fit fixture evals (table-rounds python))))
      (define key (string-append set "-logloss"))
      (check-regexp-match #rx"; 12 of 12 differ"
                          (python-difference key (dict-ref python key) (dict-ref scores key))))))
