#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list flatten)
           rackunit
           (only-in syntax/parse/define define-syntax-parse-rule)
           (only-in threading ~>)
           "../main.rkt"
           "categorical-table.rkt"
           "estimator-data.rkt"
           "refusal.rkt")

  (define (history result)
    (booster-eval-history (booster-of result)))

  (test-case "a list of text is labels with one for each row, and otherwise column names"
    (define table (columns->table '(("a" 1 2 3) ("b" 1 0 1) ("c" 1 1 0))))
    (define-syntax-parse-rule (check-width expected y)
      (check-equal? (~> (xgb-classifier-fit table y #:params quiet)
                        (xgb-classifier-predict table)
                        flatten
                        length)
                    expected))
    (check-width 6 '("b" "c"))
    (check-width 3 '("a" "b" "a"))
    (refused contract xgb-classifier-fit ("the y argument of" "X has no column named \"d\"")
             (xgb-classifier-fit table '("b" "d")))
    (define two-rows (columns->table '(("a" 1 2) ("b" 1 0) ("c" 1 1))))
    (check-equal? (xgb-regressor-result-n-features-in
                   (xgb-regressor-fit two-rows '("b" "c") #:params quiet
                                      #:eval-set (list (cons table '("b" "c")))
                                      #:verbose-eval #f))
                  1))

  (test-case "text labels in the wrong number are not taken for columns"
    (define table (columns->table '(("a" 1 2 3 4) ("b" 0 1 0 1) ("c" 1 1 0 0))))
    (define-syntax-parse-rule (check-text y sentence)
      (begin
        (refused contract xgb-classifier-fit ("the y argument of" sentence)
                 (xgb-classifier-fit table y))
        (refused contract xgb-rf-classifier-fit ("the y argument of" sentence)
                 (xgb-rf-classifier-fit table y))
        (refused contract xgb-classifier-fit
                 ("the #:eval-set argument of" (string-append "\"validation_0\": " sentence))
                 (xgb-classifier-fit table '(no yes no yes) #:eval-set (list (cons table y))))))
    (check-text '("no" "yes" "no") "3 values for 4 rows")
    (check-text '(x y z) "3 values for 4 rows")
    (check-text '("b" "d") "X has no column named \"d\"")
    (check-text '("b" "c" "b") "column \"b\" is there twice"))

  (test-case "text labels are not columns, whatever they say"
    (define table (columns->table '(("a" 1 2 3 4) ("b" 0 1 0 1))))
    (define labels '("a" "b" "a" "b"))
    (define X '((1) (2) (3) (4)))
    (for ([fit-rows (in-list (list xgb-classifier-fit xgb-rf-classifier-fit))])
      (define (fit data)
        (fit-rows data labels #:columns (and (not (eq? data X)) '("a"))
                  #:params quiet #:eval-set (list (cons data labels)) #:verbose-eval #f))
      (define of-table (fit table))
      (check-equal? (xgb-classifier-result-n-features-in of-table) 1)
      (check-equal? (xgb-classifier-result-classes of-table) '("a" "b"))
      (check-equal? (history of-table) (history (fit X)))))

  (test-case "a list of names in y makes one a list of names in an evaluation set"
    (define table (columns->table '(("a" 1 2 3 4) ("b" 0 1 0 1) ("z" "u" "v" "v" "u"))))
    (define row (columns->table '(("a" 1) ("b" 1) ("z" "v"))))
    (define (fit y target)
      (xgb-classifier-fit table y #:columns '("a") #:params quiet
                          #:eval-set (list (cons row target)) #:verbose-eval #f))
    (check-equal? (history (fit '("b") '("b"))) (history (fit '("b") '(1))))
    (check-equal? (history (fit '("z") '(z))) (history (fit "z" "z")))
    (refused contract xgb-classifier-fit
             ("the #:eval-set argument of" "\"validation_0\": X has no column named \"v\"")
             (fit '("z") '("v")))
    (check-equal? (history (fit "z" '("v"))) (history (fit "z" "z")))))
