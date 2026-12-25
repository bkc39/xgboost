#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in racket/dict dict-keys dict-ref in-dict)
           (only-in racket/list first flatten last make-list)
           (only-in racket/match match-define match-lambda)
           (only-in racket/port with-output-to-string)
           (only-in racket/string string-split)
           rackunit
           (only-in threading ~> ~>>)
           (only-in "../core/callback.rkt"
                    print-scores
                    training-callback-after-iteration
                    training-callback-after-training
                    training-callback-before-training)
           "../main.rkt"
           "python-fixture.rkt")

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

  (define (population-std numbers)
    (define center (mean numbers))
    (~> (map (λ (number) (expt (- number center) 2)) numbers) mean sqrt))

  (define (cross-validate fixture rounds)
    (define dtrain (~> fixture fixture->evals (dict-ref "train")))
    (define folds
      (for/list ([fold (in-list (fixture-ref fixture 'cv 'folds))])
        (define evals
          (for/list ([set (in-list '("train" "test"))])
            (cons set (~>> set string->symbol (fixture-ref fold) (dmatrix-slice dtrain)))))
        (score-table (fit fixture evals rounds))))
    (for*/list ([key (in-list (dict-keys (first folds)))]
                [(suffix statistic) (in-hash (hash "-mean" mean "-std" population-std))])
      (define by-fold (map (λ (scores) (dict-ref scores key)) folds))
      (cons (string-append key suffix)
              (apply map (λ scores (statistic scores)) by-fold))))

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
      (check-scores (string-append name " cv")
                    (fixture-ref fixture 'cv 'scores)
                    (cross-validate fixture (fixture-value fixture 'cv 'rounds)))
      (define stopped (fixture-ref fixture 'cv 'early-stopping 'scores))
      (check-scores (string-append name " cv with early stopping")
                    stopped
                    (cross-validate fixture (table-rounds stopped)))))

  (for-each check-fixture fixture-names)

  (define (label-errors predictions dm)
    (define errors
      (for/list ([prediction (in-list (f32vector->list predictions))] [label (in-list (dmatrix-label dm))])
        (abs (- prediction label))))
    (list (cons "brier" (mean (map (λ (error) (* error error)) errors)))
          (cons "worst" (apply max errors))))

  (test-case "two custom metrics give Python's scores and stop where it does"
    (for ([name (in-list '("regression" "binary"))])
      (define fixture (read-fixture name))
      (define what (string-append name " with custom metrics"))
      (define booster
        (fit fixture (fixture->evals fixture) (fixture-value fixture 'custom-metric 'rounds)
             #:patience (fixture-value fixture 'custom-metric 'patience)
             #:metric-fn label-errors))
      (check-history what (fixture-ref fixture 'custom-metric 'history)
                     (booster-eval-history booster))
      (check-best what fixture 'custom-metric booster)))

  (test-case "with a custom objective the metric gets the margins that Python's gets"
    (define fixture (read-fixture "binary"))
    (define evals (fixture->evals fixture))
    (define (margin-range margins _dm)
      (define all (f32vector->list margins))
      (list (cons "lowest" (apply min all)) (cons "highest" (apply max all))))
    (define booster
      (fit fixture evals (fixture-value fixture 'custom-objective 'rounds)
           #:objective-fn logistic-loss #:metric-fn margin-range))
    (check-trained "binary with a custom objective" fixture 'custom-objective booster evals))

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
