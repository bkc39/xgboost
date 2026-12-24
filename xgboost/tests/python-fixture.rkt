#lang racket/base

(require (only-in racket/format ~a)
         (only-in racket/list flatten)
         (only-in racket/match match)
         racket/runtime-path)

(provide fixture-names
         fixture-ref
         fixture-value
         python-difference
         read-fixture)

(define-runtime-path fixtures "python")

(define fixture-names '("regression" "binary" "multiclass-softprob" "multiclass-softmax"))

(define (read-fixture name)
  (call-with-input-file* (build-path fixtures (string-append name ".rktd")) read))

(define (fixture-ref fixture . path)
  (for/fold ([fields fixture]) ([key (in-list path)])
    (cdr (or (assq key fields)
             (raise-arguments-error 'fixture-ref "no such field" "field" key "path" path)))))

(define (fixture-value fixture . path)
  (match (apply fixture-ref fixture path)
    [(list value) value]))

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
  (define scores (cddr (last (fixture-ref regression 'training 'history))))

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

  (test-case "a missing field is an error that names it"
    (check-exn #rx"no such field.*field: 'nothing" (lambda () (fixture-ref regression 'cv 'nothing)))))
