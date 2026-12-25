#lang racket/base

;; Iteration ranges, base margins and widths that a prediction refuses.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/list make-list)
           rackunit
           "../main.rkt"
           "input-kinds.rkt"
           "refusals.rkt")

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
  (define names '("a" "b"))
  (define dm (dmatrix rows))
  (define-values (indptr indices entries) (rows->csr rows))
  (define columns (rows->columns rows))

  (define (fit #:labels [labels '(1.0 2.0 3.0 4.0)] #:rounds [rounds 3] #:params [params '()])
    (train rows
           #:labels labels
           #:rounds rounds
           #:params `((verbosity . 0) (min_child_weight . 0) ,@params)))

  (define model (fit))
  (define linear (fit #:params '((booster . "gblinear"))))
  (define dart (fit #:params '((booster . "dart"))))
  (define three-classes
    (fit #:labels '(0 1 2 0) #:params '((objective . "multi:softprob") (num_class . 3))))

  (define in-place
    (hash 'inplace-predict
          (lambda (b #:iteration-range [range '(0 . 0)] #:base-margin [margin #f])
            (inplace-predict b rows #:iteration-range range #:base-margin margin))
          'inplace-predict-csr
          (lambda (b #:iteration-range [range '(0 . 0)] #:base-margin [margin #f])
            (inplace-predict-csr b indptr indices entries 2
                                 #:iteration-range range #:base-margin margin))
          'inplace-predict-columns
          (lambda (b #:iteration-range [range '(0 . 0)] #:base-margin [margin #f])
            (inplace-predict-columns b columns #:iteration-range range #:base-margin margin))))

  (define predictors
    (hash-set in-place
              'predict
              (lambda (b #:iteration-range [range '(0 . 0)] #:base-margin [margin #f])
                (predict b rows #:iteration-range range #:base-margin margin))))

  (define (check-range-refused b range #:output [output #f] . patterns)
    (define all (cons "the #:iteration-range argument of" patterns))
    (if output
        (check-refused 'contract 'predict all
                       (lambda () (predict b dm #:output output #:iteration-range range)))
        (for ([(who predict-with) (in-hash predictors)])
          (check-refused 'contract who all
                         (lambda () (predict-with b #:iteration-range range))))))

  (test-case "a range past the last round is refused"
    (for ([range (in-list `((0 . 4) (3 . 0) (3 . 3) (3 . 5) (7 . 0) (0 . ,(expt 2 32))
                            (,(expt 2 32) . 0) (0 . ,(expt 2 64)) (,(expt 2 70) . 1)))])
      (check-range-refused model range "the model has 3 rounds" (format "given: '~s" range)))
    (define untrained (fit #:rounds 0))
    (check-range-refused untrained '(0 . 1) "the model has 0 rounds")
    (check-range-refused (booster-slice model 0 1) '(1 . 0) "the model has 1 round")
    (check-equal? (length (predict untrained rows)) 4))

  (test-case "a range without rounds is refused"
    (for ([range (in-list '((1 . 1) (2 . 1)))])
      (check-range-refused model range "the range has no rounds; the model has 3")))

  (test-case "a range that is no pair of rounds is refused"
    (for ([range (in-list '(2 #f (0 2) (0 . -1) (-1 . 0) (0.0 . 2) (0 . best) last))])
      (check-range-refused model range "expected a pair of the first round and the one after the last")))

  (test-case "contributions, interactions and leaves refuse a later beginning"
    (for ([output (in-list '(contribs approx-contribs interactions approx-interactions leaf))])
      (for ([range (in-list '((1 . 2) (1 . 0)))])
        (check-range-refused model range #:output output
                             (format "'~a needs a range that begins at 0" output)
                             "booster-slice"))
      (check-range-refused model '(0 . 4) #:output output "the model has 3 rounds")
      (check-equal? (length (predict model dm #:output output #:iteration-range '(0 . 2))) 4)))

  (test-case "a gblinear model refuses a part of its rounds"
    (for ([range (in-list '((0 . 2) (1 . 3) (1 . 0)))])
      (check-range-refused linear range "a gblinear model has only its last round, 2"))
    (check-equal? (predict linear rows #:iteration-range '(0 . 3)) (predict linear rows)))

  (test-case "'best needs a best round that the model has"
    (check-range-refused model 'best "the model was not trained with early stopping")
    (define shortened (booster-slice model 0 2))
    (booster-set-attr! shortened "best_iteration" "2")
    (check-range-refused shortened 'best "the model has 2 rounds"))

  (test-case "a base margin has one number for each row and output"
    (define in-margin "the #:base-margin argument of")
    (for ([(who predict-with) (in-hash predictors)])
      (define (check-margin b margin . patterns)
        (check-refused 'contract who (cons in-margin patterns)
                       (lambda () (predict-with b #:base-margin margin))))
      (for ([n (in-list '(0 1 3 5 8))])
        (check-margin model (make-list n 1.0)
                      (format "~a values for 4 rows of 1 output, which need 4" n)))
      (for ([n (in-list '(0 3 4 24))])
        (check-margin three-classes (make-f32vector n 1.0)
                      (format "~a values for 4 rows of 3 outputs, which need 12" n)))
      (check-margin model 5 "expected a sequence with one entry per row")
      (check-margin model "a" "X has no column names")
      (for ([bad (in-list '(+nan.0 +inf.0 a))])
        (check-refused 'read who '("#:base-margin has" "row: 1")
                       (lambda () (predict-with model #:base-margin (list 1 bad 1 1)))))))

  (test-case "a column gives a margin to a model with one output"
    (define in-margin "the #:base-margin argument of")
    (define cells (for/list ([row (in-list rows)] [m (in-list '(1 0 2 5))]) (append row (list m))))
    (define named-model (train (rows->table rows names) #:labels '(1 2 3 4) #:verbosity 0))
    (for ([convert (in-list (list rows->table rows->dataframe))]
          #:when #t
          [(who predict-with)
           (in-hash (hash 'predict predict 'inplace-predict inplace-predict))])
      (define X (convert cells '("a" "b" "m")))
      (check-refused 'contract who (list in-margin "X has no column named \"z\"")
                     (lambda () (predict-with named-model X #:base-margin "z")))
      (check-refused 'contract who '("#:columns has \"m\", the column of #:base-margin")
                     (lambda ()
                       (predict-with named-model X #:base-margin "m" #:columns '("a" "m"))))
      (check-refused 'contract who (list in-margin "4 values for 4 rows of 3 outputs")
                     (lambda () (predict-with three-classes X #:base-margin "m")))
      (check-equal? (predict-with named-model X #:base-margin "m")
                    (predict-with named-model rows #:base-margin '(1 0 2 5)))))

  (test-case "a dart model takes a base margin on a DMatrix, not in place"
    (for ([(who predict-with) (in-hash in-place)])
      (check-refused 'contract who
                     '("the #:base-margin argument of"
                       "a dart model takes no base margin in place; give it to dmatrix")
                     (lambda () (predict-with dart #:base-margin '(1 2 3 4))))
      (check-equal? (length (predict-with dart)) 4))
    (define margin '(1.0 2.0 3.0 4.0))
    (check-equal? (predict dart rows #:base-margin margin)
                  (predict dart (dmatrix rows #:base-margin margin))))

  (test-case "SHAP outputs need a DMatrix with all of the model's features"
    (define narrow (dmatrix (map (lambda (row) (list (car row))) rows)))
    (for ([output (in-list '(contribs approx-contribs interactions approx-interactions))])
      (refused read predict ("does not have the model's number of features" "columns: 1")
               (predict model narrow #:output output)))
    (for ([output (in-list '(value margin leaf))])
      (check-equal? (length (predict model narrow #:output output)) 4)))

  (test-case "what XGBoost refuses is reported by the function that was called"
    (for ([(who predict-with) (in-hash in-place)])
      (check-exn (regexp (format "^~a: .*Inplace predict is not supported" who))
                 (lambda () (predict-with linear))))
    (check-exn #rx"^predict: "
               (lambda () (predict linear dm #:output 'leaf)))))
