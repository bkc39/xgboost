#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/dict dict-keys dict-ref in-dict)
           (only-in racket/list first last make-list)
           (only-in racket/match match-define match-lambda)
           rackunit
           (only-in threading ~> ~>>)
           "../main.rkt"
           "python-fixture.rkt")

  (define (fixture->evals fixture)
    (for/list ([set (in-list '("train" "eval"))])
      (define field (string->symbol set))
      (cons set
            (make-dmatrix (fixture-ref fixture field 'rows)
                          #:labels (fixture-ref fixture field 'labels)
                          #:weights (fixture-weights fixture field)))))

  (define (fixture-params fixture)
    (map (match-lambda [(list key value) (cons key value)]) (fixture-ref fixture 'params)))

  (define (train-with-scores fixture evals rounds)
    (define dtrain (dict-ref evals "train"))
    (define booster
      (train dtrain #:params (fixture-params fixture) #:rounds 0 #:evals evals))
    (define by-round
      (for/list ([round (in-range rounds)])
        (booster-update-one-iter! booster round dtrain)
        (~> booster (eval-one-iter round evals) parse-eval-line)))
    (values booster
            (for/hash ([key (in-hash-keys (last by-round))])
              (values key (map (λ (scores) (hash-ref scores key +nan.0)) by-round)))))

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
        (define-values (_booster scores) (train-with-scores fixture evals rounds))
        scores))
    (for*/hash ([key (in-hash-keys (first folds))]
                [(suffix statistic) (in-hash (hash "-mean" mean "-std" population-std))])
      (define by-fold (map (λ (scores) (hash-ref scores key)) folds))
      (values (string-append key suffix)
              (apply map (λ scores (statistic scores)) by-fold))))

  (define (history->table history)
    (map (match-lambda [(list* set metric scores) (cons (string-append set "-" metric) scores)])
         history))

  (define (table-rounds table)
    (match-define (cons (cons _key scores) _) table)
    (length scores))

  (define (check-scores name python racket)
    (for ([(key scores) (in-dict python)])
      (check-false (python-difference (string-append name " " key)
                                      scores
                                      (hash-ref racket key '())
                                      #:position "round")))
    (check-equal? (~> racket hash-keys (sort string<?))
                  (~> python dict-keys (sort string<?))))

  (define (check-fixture name)
    (define fixture (read-fixture name))

    (test-case (string-append name ": the fixture is of the XGBoost under test")
      (check-equal? (fixture-value fixture 'case) name)
      (check-equal? (fixture-value fixture 'xgboost) (xgboost-version)))

    (test-case (string-append name ": training and scores equal Python's")
      (define evals (fixture->evals fixture))
      (define rounds (fixture-value fixture 'training 'rounds))
      (define at-once
        (~> evals
            (dict-ref "train")
            (train #:params (fixture-params fixture) #:rounds rounds #:evals evals)))
      (for ([(set matrix) (in-dict evals)])
        (check-false (python-difference
                      (string-append name " " set)
                      (fixture-ref fixture 'training 'predictions (string->symbol set))
                      (predict at-once matrix))))
      (define-values (_booster scores) (train-with-scores fixture evals rounds))
      (check-scores name (~> fixture (fixture-ref 'training 'history) history->table) scores))

    (test-case (string-append name ": the best iteration's and all rounds' results equal Python's")
      (define evals (fixture->evals fixture))
      (define deval (dict-ref evals "eval"))
      (define best (fixture-value fixture 'early-stopping 'best-iteration))
      (define table (~> fixture (fixture-ref 'early-stopping 'history) history->table))
      (define-values (booster scores) (train-with-scores fixture evals (table-rounds table)))
      (check-scores (string-append name " with early stopping") table scores)
      (match-define (cons deciding _) (last table))
      (check-false (python-difference
                    (string-append name " best score")
                    (fixture-ref fixture 'early-stopping 'best-score)
                    (~> scores (hash-ref deciding) (list-ref best) list)))
      (check-false (python-difference
                    (string-append name " eval at the best iteration")
                    (fixture-ref fixture 'early-stopping 'predictions 'eval-best-iteration)
                    (predict booster deval #:iteration-end (add1 best))))
      (check-false (python-difference
                    (string-append name " eval after all rounds")
                    (fixture-ref fixture 'early-stopping 'predictions 'eval-all-rounds)
                    (predict booster deval))))

    (test-case (string-append name ": cross-validation scores equal Python's")
      (check-scores (string-append name " cv")
                    (fixture-ref fixture 'cv 'scores)
                    (cross-validate fixture (fixture-value fixture 'cv 'rounds)))
      (define stopped (fixture-ref fixture 'cv 'early-stopping 'scores))
      (check-scores (string-append name " cv with early stopping")
                    stopped
                    (cross-validate fixture (table-rounds stopped)))))

  (for-each check-fixture fixture-names)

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
    (define python (~> fixture (fixture-ref 'training 'history) history->table))
    (for ([set (in-list '("train" "eval"))])
      (define evals (fixture->evals fixture))
      (define matrix (dict-ref evals set))
      (dmatrix-set-weight! matrix (make-list (dmatrix-rows matrix) 1.0))
      (define-values (_booster scores) (train-with-scores fixture evals (table-rounds python)))
      (define key (string-append set "-logloss"))
      (check-regexp-match #rx"; 12 of 12 differ"
                          (python-difference key (dict-ref python key) (hash-ref scores key))))))
