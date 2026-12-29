#lang racket/base

;; Outputs, iteration ranges, base margins and widths that a prediction refuses.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/file make-temporary-file)
           (only-in racket/list flatten make-list)
           rackunit
           "../main.rkt"
           "input-kinds.rkt"
           "predictors.rkt"
           "refusal.rkt")

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
  (define names '("a" "b"))
  (define dm (dmatrix rows))

  (define ys '(1.0 2.0 3.0 4.0))

  (define (fit #:labels [labels ys] #:rounds [rounds 3] #:params [params '()])
    (train rows
           #:labels labels
           #:rounds rounds
           #:params `((verbosity . 0) (min_child_weight . 0) ,@params)))

  (define model (fit))
  (define linear (fit #:params '((booster . "gblinear"))))
  (define dart (fit #:params '((booster . "dart"))))
  (define three-classes
    (fit #:labels '(0 1 2 0) #:params '((objective . "multi:softprob") (num_class . 3))))

  (define in-place (in-place-predictors rows))
  (define all-predictors (predictors rows))

  (define (check-range-refused b range #:output [output #f] . patterns)
    (define all (cons "the #:iteration-range argument of" patterns))
    (if output
        (check-refused 'contract 'predict all
                       (lambda () (predict b dm #:output output #:iteration-range range)))
        (for ([(who predict-with) (in-hash all-predictors)])
          (check-refused 'contract who all
                         (lambda () (predict-with b #:iteration-range range))))))

  (test-case "a range past the last round is refused"
    (for ([range (in-list `((0 . 4) (3 . 0) (3 . 3) (3 . 5) (7 . 0) (0 . ,(expt 2 32))
                            (,(expt 2 32) . 0) (0 . ,(expt 2 64)) (,(expt 2 70) . 1)))])
      (check-range-refused model range "the model has 3 rounds" (format "given: '~s" range)))
    (check-range-refused (fit #:rounds 0) '(0 . 1) "the model has 0 rounds")
    (check-range-refused (booster-slice model 0 1) '(1 . 0) "the model has 1 round"))

  (test-case "a range without rounds is refused"
    (for ([range (in-list '((1 . 1) (2 . 1)))])
      (check-range-refused model range "the range has no rounds; the model has 3")))

  (test-case "a range that is no pair of rounds is refused"
    (for ([range (in-list '(2 #f (0 2) (0 . -1) (-1 . 0) (0.0 . 2) (0 . best) last))])
      (check-range-refused model range "expected a pair of the first round and the one after the last")))

  (test-case "contributions, interactions and leaves refuse a later beginning"
    (for ([output (in-list '(contribs approx-contribs interactions leaf))])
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
    (for ([(who predict-with) (in-hash all-predictors)])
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

  (test-case "a base margin in rows has one number for each output"
    (for ([(who predict-with) (in-hash all-predictors)])
      (define (check-margin kind b margin . patterns)
        (check-refused kind who patterns (lambda () (predict-with b #:base-margin margin))))
      (define in-margin "the #:base-margin argument of")
      (check-margin 'contract three-classes '((1 2 3) (1 2) (1 2 3) (1 2 3))
                    in-margin "row 1 has 2 values, the model has 3 outputs")
      (check-margin 'contract three-classes (make-vector 4 (f32vector 1.0 2.0 3.0 4.0))
                    in-margin "row 0 has 4 values, the model has 3 outputs")
      (check-margin 'contract model '((1) (1) (1) (1 2))
                    in-margin "row 3 has 2 values, the model has 1 output")
      (check-margin 'contract three-classes (make-list 5 '(1 2 3))
                    in-margin "5 rows of values for 4 rows")
      (check-margin 'contract three-classes '((1 2 3) 1 (1 2 3) (1 2 3))
                    in-margin "row 1 is not a list")
      (check-margin 'read three-classes '((1 2 3) (1 2 +nan.0) (1 2 3) (1 2 3))
                    "#:base-margin has a missing value" "row: 1" "output: 2")
      (check-margin 'read three-classes '((1 2 3) (1 2 3) (a 2 3) (1 2 3))
                    "#:base-margin has an element that is not a real number"
                    "row: 2" "output: 0" "element: 'a")))

  (test-case "a column gives a margin to a model with one output"
    (define in-margin "the #:base-margin argument of")
    (define cells (for/list ([row (in-list rows)] [m (in-list '(1 0 2 5))]) (append row (list m))))
    (define named-model (train (rows->table rows names) #:labels '(1 2 3 4) #:verbosity 0))
    (for* ([convert (in-list (list rows->table rows->dataframe))]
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

  (test-case "a dart model takes a base margin on a DMatrix, and in place"
    (define margin '(1.0 2.0 3.0 4.0))
    (for ([predict-with (in-hash-values in-place)])
      (check-equal? (predict-with dart #:base-margin margin)
                    (predict dart rows #:base-margin margin)))
    (check-equal? (predict dart rows #:base-margin margin)
                  (predict dart (dmatrix rows #:base-margin margin))))

  (test-case "XGBoost has no approximate interactions"
    (check-refused 'contract 'predict '("the #:output argument of")
                   (lambda () (predict model dm #:output 'approx-interactions))))

  (test-case "SHAP outputs need a DMatrix with all of the model's features"
    (define narrow (dmatrix (map (lambda (row) (list (car row))) rows)))
    (for ([output (in-list '(contribs approx-contribs interactions))])
      (refused read predict ("does not have the model's number of features" "columns: 1")
               (predict model narrow #:output output)))
    (for ([output (in-list '(value margin leaf))])
      (check-equal? (length (predict model narrow #:output output)) 4)))

  (test-case "trees of several outputs have no approximate contributions"
    (define params '((multi_strategy . multi_output_tree)
                     (objective . "multi:softprob")
                     (num_class . 3)
                     (num_parallel_tree . 3)))
    (define trained (fit #:labels '(0 1 2 0) #:rounds 4 #:params params))
    (define (reload b [format "ubj"])
      (model-bytes->booster (booster->model-bytes b #:format format)))
    (define (load-saved b extension)
      (define file (make-temporary-file (string-append "~a." extension)))
      (save-model b file)
      (begin0 (load-model file)
        (delete-file file)))
    (define reset (reload trained))
    (booster-reset! reset)
    (define (train-on b strategy)
      (booster-set-param! b 'multi_strategy strategy)
      (booster-update-one-iter! b (booster-boosted-rounds b) (dmatrix rows #:labels '(0 1 2 0)))
      b)
    (define boosters
      (hash 'trained trained
            'json (load-saved trained "json")
            'ubj (load-saved trained "ubj")
            'json-bytes (reload trained "json")
            'ubj-bytes (reload trained)
            'snapshot (bytes->booster (booster->bytes trained))
            'slice (booster-slice trained 0 2)
            'loaded-slice (reload (booster-slice trained 1 3))
            'slice-of-loaded (booster-slice (reload trained) 0 4 2)
            'reset reset
            'trained-further (train-on (reload trained) 'one_output_per_tree)
            'last-round-only (reload (train-on (reload three-classes) 'multi_output_tree))))
    (for* ([(how b) (in-hash boosters)]
           [X (in-list (list rows dm))])
      (with-check-info (['booster how])
        (check-refused 'contract 'predict
                       (list "the #:output argument of" "multi_output_tree" "'approx-contribs")
                       (lambda () (predict b X #:output 'approx-contribs)))))
    (for* ([b (in-hash-values boosters)]
           [output (in-list '(value margin contribs interactions leaf))])
      (check-equal? (length (predict b dm #:output output)) 4)))

  (test-case "trees have contributions that add up, however they were trained and loaded"
    (define (sums contributions)
      (for/list ([row (in-list contributions)])
        (if (list? (car row)) (sums row) (apply + row))))
    (define forest
      (fit #:labels '(0 1 2 0)
           #:params '((objective . "multi:softprob") (num_class . 3) (num_parallel_tree . 2))))
    (define one-output (fit #:params '((multi_strategy . multi_output_tree))))
    (define several-outputs
      (fit #:labels '(0 1 2 0)
           #:params '((multi_strategy . multi_output_tree)
                      (objective . "multi:softprob")
                      (num_class . 3))))
    (for ([b (in-list (list model three-classes forest linear dart one-output several-outputs))])
      (define loaded (model-bytes->booster (booster->model-bytes b)))
      (for ([sum (in-list (flatten (sums (predict loaded dm #:output 'contribs))))]
            [margin (in-list (flatten (predict loaded dm #:output 'margin)))])
        (check-= sum margin 1e-5))))

  (test-case "a booster without a model is refused by the function that was called"
    (define untrained (booster))
    (define with-parameter (booster))
    (booster-set-param! with-parameter "eta" 0.5)
    (define after-refused-round (booster))
    (check-exn exn:fail?
               (lambda () (booster-update-one-iter! after-refused-round 0 (dmatrix rows))))
    (define (check-untrained who thunk)
      (check-refused 'contract who (list "the model is not trained" #rx"blaming: [^\n]*/tests/")
                     thunk))
    (for* ([(who predict-with) (in-hash all-predictors)]
           [b (in-list (list untrained with-parameter after-refused-round))])
      (check-untrained who (lambda () (predict-with b)))
      (check-untrained who (lambda () (predict-with b #:base-margin '(1 2 3 4))))
      (check-untrained who (lambda () (predict-with b #:iteration-range '(0 . 1)))))
    (for ([output (in-list '(contribs interactions leaf))])
      (check-untrained 'predict (lambda () (predict untrained dm #:output output))))
    (check-untrained 'predict (lambda () (predict untrained (rows->table rows names))))
    (for ([(who use)
           (in-hash (hash 'booster-eval-one-iter
                          (lambda (b) (booster-eval-one-iter b 0 (list (cons "set" dm))))
                          'save-model (lambda (b) (save-model b "no-model.ubj"))
                          'booster->model-bytes booster->model-bytes
                          'booster-dump booster-dump
                          'booster-feature-score booster-feature-score
                          'booster-reset! booster-reset!))])
      (check-untrained who (lambda () (use untrained)))))

  ;; As in Python, whose train ends with a reset.
  (test-case "a training without rounds gives the first score"
    (define first-score (fit #:rounds 0))
    (define sets (list (cons "set" (dmatrix rows #:labels ys))))
    (for ([predict-with (in-hash-values all-predictors)])
      (check-equal? (predict-with first-score) (map (lambda (_y) 2.5) ys)))
    (check-regexp-match #rx"set-rmse" (booster-eval-one-iter first-score 0 sets))
    (check-equal? (predict (model-bytes->booster (booster->model-bytes first-score)) dm)
                  (predict first-score dm))
    (define unlabeled (train dm #:rounds 0))
    (check-refused 'contract 'predict '("the model is not trained")
                   (lambda () (predict unlabeled dm)))
    (booster-train-one-iter! unlabeled 0 dm ys '(1.0 1.0 1.0 1.0))
    (check-equal? (length (predict unlabeled dm)) 4))

  (test-case "a wrong parameter is not taken for a missing training"
    (define b (booster))
    (check-exn #rx"^booster-set-param!: .*reg:nothing"
               (lambda () (booster-set-param! b "objective" "reg:nothing")))
    (check-exn #rx"^predict: .*reg:nothing" (lambda () (predict b dm)))
    (check-exn #rx"^save-model: .*reg:nothing" (lambda () (save-model b "no-model.ubj"))))

  (test-case "a damaged best round is reported by the function that was called"
    (define damaged (booster-slice model 0 2))
    (booster-set-attr! damaged "best_iteration" "two")
    (for ([(who predict-with) (in-hash all-predictors)])
      (check-refused 'read who '("the model's attribute best_iteration is not a round's number" "two")
                     (lambda () (predict-with damaged #:iteration-range 'best)))))

  (test-case "what XGBoost refuses is reported by the function that was called"
    (for ([(who predict-with) (in-hash in-place)])
      (check-exn (regexp (format "^~a: .*Inplace predict is not supported" who))
                 (lambda () (predict-with linear))))
    (check-exn #rx"^predict: "
               (lambda () (predict linear dm #:output 'leaf)))))
