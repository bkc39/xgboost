#lang racket/base

;; test-runtime first: it pins OpenMP before the FFI loads.
(require "../private/test-runtime.rkt" ;; noqa
         (only-in ffi/vector f32vector->list f32vector-length f32vector-ref)
         (only-in racket/format ~a)
         (only-in racket/list flatten)
         (only-in racket/match match match-lambda)
         (only-in racket/path path-has-extension?)
         racket/runtime-path
         (only-in threading ~>)
         (only-in "../main.rkt" dmatrix dmatrix-label dmatrix-rows dmatrix-weight))

(provide categorical-fixture-names
         estimator-fixture-names
         fixture->evals
         fixture-names
         fixture-params
         fixture-ref
         fixture-value
         fixture-weights
         logistic-loss
         prediction-fixture-names
         python-difference
         quantile-fixture-names
         read-categorical-fixture
         read-estimator-fixture
         read-fixture
         read-prediction-fixture
         read-quantile-fixture
         read-tree-fixture
         softmax-loss
         tree-fixture-names)

(define-runtime-path fixtures "python")

(define prediction-fixtures (build-path fixtures "predictions"))
(define categorical-fixtures (build-path fixtures "categorical"))
(define estimator-fixtures (build-path fixtures "estimators"))
(define quantile-fixtures (build-path fixtures "quantile"))
(define tree-fixtures (build-path fixtures "trees"))

(define (names-in directory)
  (for/list ([file (in-list (directory-list directory))]
             #:when (path-has-extension? file #".rktd"))
    (~> file (path-replace-extension #"") path->string)))

(define ((reader directory) name)
  (call-with-input-file* (build-path directory (string-append name ".rktd")) read))

(define fixture-names (names-in fixtures))
(define prediction-fixture-names (names-in prediction-fixtures))
(define categorical-fixture-names (names-in categorical-fixtures))
(define estimator-fixture-names (names-in estimator-fixtures))
(define quantile-fixture-names (names-in quantile-fixtures))
(define tree-fixture-names (names-in tree-fixtures))

(define read-fixture (reader fixtures))
(define read-prediction-fixture (reader prediction-fixtures))
(define read-categorical-fixture (reader categorical-fixtures))
(define read-estimator-fixture (reader estimator-fixtures))
(define read-quantile-fixture (reader quantile-fixtures))
(define read-tree-fixture (reader tree-fixtures))

(define (fixture-ref fixture . path)
  (for/fold ([fields fixture]) ([key (in-list path)])
    (cdr (or (assq key fields)
             (raise-arguments-error 'fixture-ref "no such field" "field" key "path" path)))))

(define (fixture-weights fixture set)
  (match (assq 'weights (fixture-ref fixture set))
    [(cons _ weights) weights]
    [#f #f]))

(define (fixture-value fixture . path)
  (match (apply fixture-ref fixture path)
    [(list value) value]))

(define (fixture->evals fixture)
  (for/list ([set (in-list '("train" "eval"))])
    (define field (string->symbol set))
    (cons set
          (dmatrix (fixture-ref fixture field 'rows)
                   #:labels (fixture-ref fixture field 'labels)
                   #:weights (fixture-weights fixture field)))))

(define (fixture-params fixture [field 'params])
  (map (match-lambda [(list key value) (cons key value)]) (fixture-ref fixture field)))

(define (logistic-loss margins dm)
  (for/lists (_gradient _hessian)
             ([margin (in-list (f32vector->list margins))]
              [label (in-list (dmatrix-label dm))]
              [weight (in-list (dmatrix-weight dm))])
    (define probability (/ 1.0 (+ 1.0 (exp (- margin)))))
    (values (* weight (- probability label))
            (* weight probability (- 1.0 probability)))))

(define (softmax-loss margins dm)
  (define classes (quotient (f32vector-length margins) (dmatrix-rows dm)))
  (define (exponential row class)
    (exp (f32vector-ref margins (+ (* row classes) class))))
  (for*/lists (_gradient _hessian)
              ([(label row) (in-indexed (dmatrix-label dm))]
               [total (in-value (for/sum ([class (in-range classes)]) (exponential row class)))]
               [class (in-range classes)])
    (define probability (/ (exponential row class) total))
    (values (- probability (if (= class label) 1.0 0.0))
            (* 2.0 probability (- 1.0 probability)))))

(define (matches? expected actual tolerance)
  (or (eqv? expected actual)
      (and (rational? expected)
           (rational? actual)
           (<= (abs (- expected actual)) (* tolerance (max 1 (abs expected)))))))

(define (python-difference what
                           expected
                           actual
                           #:tolerance [tolerance 1e-6]
                           #:position [position "row"])
  (define classes
    (match expected
      [(cons (? list? row) _) (length row)]
      [_ #f]))
  (define numbers (flatten expected))
  (define mismatches
    (for/list ([e (in-list numbers)]
               [a (in-list actual)]
               [i (in-naturals)]
               #:unless (matches? e a tolerance))
      (list i e a)))
  (define (place i)
    (if classes
        (~a position " " (quotient i classes) ", class " (remainder i classes))
        (~a position " " i)))
  (cond
    [(null? numbers) (~a what ": Python has no numbers to compare with")]
    [(not (= (length numbers) (length actual)))
     (~a what ": Python has " (length numbers) " numbers, Racket " (length actual))]
    [else
     (match mismatches
       ['() #f]
       [(cons (list i e a) _)
        (~a what ", " (place i) ": Python has " e ", Racket " a
            "; " (length mismatches) " of " (length numbers) " differ by more than " tolerance)])]))

(module+ test
  (require (only-in racket/list first last list-set)
           rackunit)

  (define regression (read-fixture "regression"))
  (define softprob (read-fixture "multiclass-softprob"))
  (define predictions (fixture-ref regression 'training 'predictions 'eval))
  (define probabilities (fixture-ref softprob 'training 'predictions 'eval))
  (define scores
    (match (~> regression (fixture-ref 'training 'history) last)
      [(list* _set _metric scores) scores]))

  (define (off-by numbers i relative)
    (define number (list-ref numbers i))
    (list-set numbers i (+ number (* relative (max 1 (abs number))))))

  (test-case "Python's own results match"
    (check-false (python-difference "eval" predictions predictions))
    (check-false (python-difference "eval" probabilities (flatten probabilities)))
    (check-false (python-difference "missing" '(+nan.0 +inf.0) '(+nan.0 +inf.0))))

  (test-case "one wrong prediction is reported with its row"
    (check-false (python-difference "eval" predictions (off-by predictions 79 9e-7)))
    (check-regexp-match
     #px"^regression eval, row 79: Python has \\S+, Racket \\S+; 1 of 80 differ by more than 1e-0?6$"
     (python-difference "regression eval" predictions (off-by predictions 79 1.1e-6)))
    (check-regexp-match #rx"^eval, row 26, class 1: .*; 1 of 240 differ"
                        (python-difference "eval" probabilities (off-by (flatten probabilities) 79 2e-6))))

  (test-case "one wrong score is reported with its round"
    (check-regexp-match #rx"^eval-rmse, round 3: .*; 1 of 12 differ"
                        (python-difference "eval-rmse" scores (off-by scores 3 -2e-6) #:position "round")))

  (test-case "expected and actual are reported in that order"
    (check-equal? (python-difference "eval" '(1.0 2.0 3.0) '(1.0 2.5 3.5) #:tolerance 0.1)
                  "eval, row 1: Python has 2.0, Racket 2.5; 2 of 3 differ by more than 0.1"))

  (test-case "a tolerance is relative above 1"
    (check-false (python-difference "eval" '(100.0) '(100.5) #:tolerance 0.01))
    (check-pred string? (python-difference "eval" '(100.0) '(101.5) #:tolerance 0.01)))

  (test-case "NaN and infinity match nothing else"
    (for ([pair (in-list '((1.0 +nan.0) (+nan.0 1.0) (1.0 +inf.0) (+inf.0 1.0) (+inf.0 -inf.0)))])
      (check-pred string? (python-difference "eval" (list (first pair)) (list (last pair))))))

  (test-case "a different length is reported"
    (for ([actual (in-list (list '() (cdr predictions) (cons 0.0 predictions)))])
      (check-regexp-match #rx"^eval: Python has 80 numbers, Racket (0|79|81)$"
                          (python-difference "eval" predictions actual))))

  (test-case "nothing to compare is reported"
    (for ([nothing (in-list '(() (())))])
      (check-equal? (python-difference "eval" nothing '())
                    "eval: Python has no numbers to compare with")))

  (test-case "weights are read where a fixture has them"
    (define weights (fixture-weights (read-fixture "binary") 'eval))
    (check-equal? (length weights) 80)
    (check-false (fixture-weights regression 'eval)))

  (test-case "a missing field is an error that names it"
    (check-exn #rx"no such field.*field: 'nothing" (λ () (fixture-ref regression 'cv 'nothing)))))
