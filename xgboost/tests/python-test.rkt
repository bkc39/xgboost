#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list append* last range remove-duplicates)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           "python-fixture.rkt")

  (define maximized '("auc"))

  (define (fixture->evals fixture)
    (for/list ([set (in-list '("train" "eval"))])
      (define field (string->symbol set))
      (cons set
            (make-dmatrix (fixture-ref fixture field 'rows)
                          #:labels (fixture-ref fixture field 'labels)))))

  (define (fixture-params fixture)
    (for/list ([param (in-list (fixture-ref fixture 'params))])
      (match-define (list key value) param)
      (cons key value)))

  (define (train-with-scores fixture evals rounds)
    (match-define (list (cons _ dtrain) _) evals)
    (define booster
      (train dtrain #:params (fixture-params fixture) #:rounds 0 #:evals evals))
    (values booster
            (for/list ([round (in-range rounds)])
              (booster-update-one-iter! booster round dtrain)
              (parse-eval-line (eval-one-iter booster round evals)))))

  (define (check-history name expected scores)
    (define keys
      (for/list ([series (in-list expected)])
        (match-define (list* set metric python) series)
        (define key (string-append set "-" metric))
        (define racket (map (lambda (round) (hash-ref round key +nan.0)) scores))
        (check-false (python-difference (string-append name " " key) python racket #:position "round"))
        key))
    (check-equal? (sort (hash-keys (last scores)) string<?) (sort keys string<?)))

  (define (check-rounds name series rounds)
    (check-true (positive? (length series)) name)
    (for ([scores (in-list series)])
      (check-equal? (length scores) rounds name)
      (check-true (andmap rational? scores) name)))

  (define (best-round metric scores)
    (define best (apply (if (member metric maximized) max min) scores))
    (for/first ([score (in-list scores)]
                [round (in-naturals)]
                #:when (= score best))
      round))

  (define (check-comparable name fixture)
    (test-case (string-append name ": training and scores equal Python's")
      (define evals (fixture->evals fixture))
      (match-define (list (cons _ dtrain) _) evals)
      (define rounds (fixture-value fixture 'training 'rounds))
      (define at-once
        (train dtrain #:params (fixture-params fixture) #:rounds rounds #:evals evals))
      (for ([entry (in-list evals)])
        (match-define (cons set matrix) entry)
        (check-false (python-difference
                      (string-append name " " set)
                      (fixture-ref fixture 'training 'predictions (string->symbol set))
                      (predict at-once matrix))))
      (define-values (_booster scores) (train-with-scores fixture evals rounds))
      (check-history name (fixture-ref fixture 'training 'history) scores))

    (test-case (string-append name ": predictions of the best iteration equal Python's")
      (define evals (fixture->evals fixture))
      (match-define (list _ (cons _ deval)) evals)
      (define history (fixture-ref fixture 'early-stopping 'history))
      (define-values (booster scores)
        (train-with-scores fixture evals (length (cddr (last history)))))
      (check-history name history scores)
      (check-false (python-difference
                    (string-append name " eval at the best iteration")
                    (fixture-ref fixture 'early-stopping 'predictions 'eval)
                    (predict booster
                             deval
                             #:iteration-end
                             (add1 (fixture-value fixture 'early-stopping 'best-iteration)))))))

  (define (check-read-only name fixture)
    (test-case (string-append name ": the best iteration and score are read, not yet compared")
      (define best (fixture-value fixture 'early-stopping 'best-iteration))
      (define patience (fixture-value fixture 'early-stopping 'patience))
      (define history (fixture-ref fixture 'early-stopping 'history))
      (check-rounds name (map cddr history) (+ best patience 1))
      (check-true (< (+ best patience 1) (fixture-value fixture 'early-stopping 'rounds)))
      (match-define (list* set metric scores) (last history))
      (check-equal? set "eval")
      (check-equal? (best-round metric scores) best)
      (check-equal? (list-ref scores best) (fixture-value fixture 'early-stopping 'best-score)))

    (test-case (string-append name ": cv folds and scores are read, not yet compared")
      (define rows (range (length (fixture-ref fixture 'train 'rows))))
      (define folds (fixture-ref fixture 'cv 'folds))
      (for ([fold (in-list folds)])
        (check-equal? (sort (append (fixture-ref fold 'train) (fixture-ref fold 'test)) <) rows))
      (check-equal? (sort (append* (map (lambda (fold) (fixture-ref fold 'test)) folds)) <) rows)
      (define metrics (remove-duplicates (map cadr (fixture-ref fixture 'training 'history))))
      (define keys
        (for*/list ([set (in-list '("train" "test"))]
                    [metric (in-list metrics)]
                    [statistic (in-list '("mean" "std"))])
          (string-append set "-" metric "-" statistic)))
      (define scores (fixture-ref fixture 'cv 'scores))
      (define stopped (fixture-ref fixture 'cv 'early-stopping 'scores))
      (for ([table (in-list (list scores stopped))])
        (check-equal? (sort (map car table) string<?) (sort keys string<?)))
      (check-rounds name (map cdr scores) (fixture-value fixture 'cv 'rounds))
      (define metric (last metrics))
      (define means (cdr (assoc (string-append "test-" metric "-mean") stopped)))
      (check-rounds name (map cdr stopped) (add1 (best-round metric means)))
      (check-true (< (+ (length means) (fixture-value fixture 'cv 'early-stopping 'patience))
                     (fixture-value fixture 'cv 'early-stopping 'rounds)))))

  (for ([name (in-list fixture-names)])
    (define fixture (read-fixture name))
    (test-case (string-append name ": the fixture is of the XGBoost under test")
      (check-equal? (fixture-value fixture 'case) name)
      (check-equal? (fixture-value fixture 'xgboost) (xgboost-version)))
    (check-comparable name fixture)
    (check-read-only name fixture))

  (test-case "an input has missing values"
    (define (missing? fixture set)
      (for*/or ([row (in-list (fixture-ref fixture set 'rows))]
                [value (in-list row)])
        (eqv? value +nan.0)))
    (check-true (for*/and ([name (in-list '("regression" "binary"))]
                           [set (in-list '(train eval))])
                  (missing? (read-fixture name) set)))))
