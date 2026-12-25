#lang racket/base

;; The shapes and values of `predict` and the in-place functions: those of Python
;; XGBoost, and what holds between outputs, ranges, margins and functions.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-table)
           ffi/vector
           (only-in json string->jsexpr)
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/list flatten make-list take)
           (only-in racket/match match match-define match-lambda)
           rackunit
           (only-in threading ~>)
           (only-in "../foreign.rkt" dmatrix-set-float-info!)
           "../main.rkt"
           "input-kinds.rkt"
           "predictors.rkt"
           "python-fixture.rkt"
           (only-in "trained-boosters.rkt" on-data))

  (struct trained (name fixture model rows))

  (define (->f32vector numbers)
    (list->f32vector (map real->double-flonum (flatten numbers))))

  (define (fit name)
    (define fixture (read-prediction-fixture name))
    (define dtrain
      (dmatrix (fixture-ref fixture 'train 'rows) #:weights (fixture-weights fixture 'train)))
    ;; #:labels has one number per row; two of the models have two outputs.
    (dmatrix-set-float-info! dtrain "label" (->f32vector (fixture-ref fixture 'train 'labels)))
    (define params
      (map (match-lambda [(list key value) (cons key value)]) (fixture-ref fixture 'params)))
    (trained name
             fixture
             (train dtrain #:params (cons '(verbosity . 0) params)
                    #:rounds (fixture-value fixture 'rounds))
             (fixture-ref fixture 'rows)))

  (define models (map fit prediction-fixture-names))

  (define (for-each-model check)
    (for ([t (in-list models)])
      (with-check-info (['model (trained-name t)])
        (check t))))

  (define (outputs-of t)
    (map car (fixture-ref (trained-fixture t) 'outputs)))

  (define (kind-of t)
    (dict-ref (fixture-ref (trained-fixture t) 'params) "booster" '("gbtree")))

  (define (dart? t)
    (equal? (kind-of t) '("dart")))

  (define (numbers-of p)
    (f32vector->list (predictions-vector p)))

  (define (check-python what expected p)
    (match-define (list shape numbers) expected)
    (check-equal? (predictions-shape p) shape what)
    (check-false (python-difference what numbers (numbers-of p) #:position "number")))

  (define (check-near got want tolerance)
    (check-equal? (length got) (length want))
    (for ([x (in-list got)] [y (in-list want)])
      (check-= x y (* tolerance (max 1 (abs y))))))

  (test-case "every kind of model has a fixture of the XGBoost under test"
    (check-equal? (length models) 10)
    (for-each-model
     (lambda (t)
       (check-equal? (fixture-value (trained-fixture t) 'xgboost) (xgboost-version)))))

  (test-case "shapes and values of every output equal Python's"
    (for-each-model
     (lambda (t)
       (for ([(output expected) (in-dict (fixture-ref (trained-fixture t) 'outputs))])
         (check-python (format "~a ~a" (trained-name t) output)
                       expected
                       (predict (trained-model t) (trained-rows t)
                                #:output output #:as 'predictions))))))

  (test-case "values and margins of a range equal Python's"
    (for-each-model
     (lambda (t)
       (define ranges (fixture-ref (trained-fixture t) 'ranges))
       (check-equal? (null? ranges) (equal? (trained-name t) "one-tree"))
       (for ([entry (in-list ranges)])
         (match-define (list* begin end outputs) entry)
         (for ([(output expected) (in-dict outputs)])
           (check-python (format "~a ~a of rounds ~a to ~a" (trained-name t) output begin end)
                         expected
                         (predict (trained-model t) (trained-rows t)
                                  #:output output
                                  #:iteration-range (cons begin end)
                                  #:as 'predictions)))))))

  (test-case "values and margins from a base margin equal Python's, also in place"
    (for-each-model
     (lambda (t)
       (match-define (cons margin outputs) (fixture-ref (trained-fixture t) 'margins))
       (for* ([(output expected) (in-dict outputs)]
              [(name predict-with) (in-hash (predictors (trained-rows t)))]
              #:unless (and (dart? t) (not (eq? name 'predict))))
         (check-python (format "~a ~a from a base margin, by ~a" (trained-name t) output name)
                       expected
                       (predict-with (trained-model t)
                                     #:output output
                                     #:base-margin margin
                                     #:as 'predictions))))))

  (define (list-shape v)
    (match v
      [(cons (? list? first) _) (cons (length v) (list-shape first))]
      [_ (list (length v))]))

  (test-case "every form of a result has the same numbers in the same shape"
    (for-each-model
     (lambda (t)
       (for ([output (in-list (outputs-of t))])
         (define (as form #:rows [rows (trained-rows t)])
           (predict (trained-model t) rows #:output output #:as form))
         (define shaped (as 'predictions))
         (define nested (as 'list))
         (check-equal? (flatten nested) (numbers-of shaped))
         (check-equal? (f32vector->list (as 'f32vector)) (numbers-of shaped))
         (check-equal? (apply * (predictions-shape shaped)) (length (numbers-of shaped)))
         (check-equal? (list-shape nested) (predictions-shape shaped))
         (check-true (andmap flonum? (flatten nested)))
         (define first-row (as 'predictions #:rows (take (trained-rows t) 1)))
         (check-equal? (predictions-shape first-row) (cons 1 (cdr (predictions-shape shaped))))
         (check-equal? (as 'list #:rows (take (trained-rows t) 1)) (take nested 1))))))

  (test-case "the four functions agree, with a base margin and without"
    (for-each-model
     (lambda (t)
       (define b (trained-model t))
       (define functions (predictors (trained-rows t)))
       (match-define (cons margin _) (fixture-ref (trained-fixture t) 'margins))
       (for* ([output (in-list '(value margin))]
              [base-margin (in-list (if (dart? t) '(#f) (list #f margin (->f32vector margin))))])
         (define want ((hash-ref functions 'predict) b #:output output #:base-margin base-margin))
         (for ([(name predict-with) (in-hash functions)])
           (define got (predict-with b #:output output #:base-margin base-margin))
           (with-check-info (['function name] ['output output])
             ;; An existing DMatrix may add up a dart's rounds in another order.
             (if (dart? t)
                 (check-near got want 1e-6)
                 (check-equal? got want))))))))

  (test-case "a margin prediction is a base margin, as it is and in any rows"
    (for-each-model
     (lambda (t)
       (define b (trained-model t))
       (define rows (trained-rows t))
       (define margin (predict b rows #:output 'margin))
       (define flat (->f32vector margin))
       (define forms
         (if (list? (car margin))
             (list margin (list->vector (map list->vector margin)) (map ->f32vector margin))
             (list margin (list->vector margin) (map list margin))))
       (for* ([(name predict-with) (in-hash (predictors rows))]
              #:unless (and (dart? t) (not (eq? name 'predict)))
              [form (in-list forms)])
         (with-check-info (['function name] ['margin form])
           (check-equal? (predict-with b #:base-margin form)
                         (predict-with b #:base-margin flat))))
       (define-values (indptr indices entries) (rows->csr rows))
       (for ([form (in-list forms)])
         (define by-setter (dmatrix rows))
         (dmatrix-set-base-margin! by-setter form)
         (for ([dm (in-list (list by-setter
                                  (dmatrix rows #:base-margin form)
                                  (csr->dmatrix indptr indices entries (length (car rows))
                                                #:base-margin form)))])
           (check-equal? (dmatrix-base-margin dm) (f32vector->list flat))
           (check-equal? (predict b dm) (predict b (dmatrix rows #:base-margin flat))))))))

  (test-case "a model without rounds has a row of no leaves for each row"
    (define untrained (train '((1.0) (2.0)) #:labels '(1 2) #:rounds 0 #:verbosity 0))
    (define leaves (predict untrained '((1.0) (2.0)) #:output 'leaf #:as 'predictions))
    (check-equal? (predictions-shape leaves) '(2 0))
    (check-equal? (predict untrained '((1.0) (2.0)) #:output 'leaf) '(() ())))

  (define check-nothing
    (make-keyword-procedure
     (lambda (keywords arguments predict-with b)
       (define (as form)
         (keyword-apply predict-with #:as form keywords arguments b '()))
       (check-equal? (as 'list) '())
       (check-equal? (f32vector-length (as 'f32vector)) 0)
       (match-define (predictions vector shape) (as 'predictions))
       (check-equal? (f32vector-length vector) 0)
       (check-equal? shape '(0)))))

  (test-case "data without rows has the shape (0) for every output"
    (define empty-table (dataset-table '("a" "b" "c" "d") (make-list 4 '())))
    (define empty-columns (make-list 4 (f32vector)))
    (define empty-matrix (columns->dmatrix empty-columns))
    (define csr-predict
      (on-data inplace-predict-csr (u64vector 0) (u32vector) (f32vector) 4))
    (define columns-predict (on-data inplace-predict-columns empty-columns))
    (for-each-model
     (lambda (t)
       (define b (trained-model t))
       (for ([output (in-list (outputs-of t))])
         (check-nothing (on-data predict (f32vector)) b #:ncol 4 #:output output)
         (check-nothing (on-data predict empty-table) b #:base-margin '() #:output output)
         (check-nothing (on-data predict empty-matrix) b #:output output))
       (for ([output (in-list '(value margin))])
         (check-nothing (on-data inplace-predict (f32vector)) b #:ncol 4 #:output output)
         (check-nothing (on-data inplace-predict empty-table) b #:output output)
         (check-nothing csr-predict b #:output output)
         (check-nothing columns-predict b #:output output))
       (unless (dart? t)
         (check-nothing (on-data inplace-predict empty-table) b #:base-margin '())
         (check-nothing csr-predict b #:base-margin '())
         (check-nothing columns-predict b #:base-margin (f32vector))))))

  (define (row-sums nested)
    (match nested
      [(cons (? real?) _) (apply + nested)]
      [_ (map row-sums nested)]))

  (test-case "interactions add up to contributions, and those to margins"
    (for-each-model
     (lambda (t)
       (define (output-of output)
         (predict (trained-model t) (trained-rows t) #:output output))
       (for ([contribs (in-list '(contribs approx-contribs))]
             [interactions (in-list '(interactions approx-interactions))]
             #:when (memq contribs (outputs-of t)))
         (define contributions (output-of contribs))
         (check-near (flatten (row-sums contributions)) (flatten (output-of 'margin)) 1e-4)
         (check-near (flatten (row-sums (output-of interactions))) (flatten contributions) 1e-4)))))

  (define (rounds-of t)
    (booster-boosted-rounds (trained-model t)))

  (test-case "a range predicts as the booster of those rounds does"
    (for-each-model
     (lambda (t)
       (unless (or (dart? t) (= (rounds-of t) 1))
         (for* ([(begin end) (in-dict '((0 . 1) (0 . 3) (1 . 4) (2 . 0) (4 . 5)))]
                [output (in-list (outputs-of t))]
                #:when (or (zero? begin) (memq output '(value margin))))
           (define slice (booster-slice (trained-model t) begin (if (zero? end) (rounds-of t) end)))
           (define from-range
             (predict (trained-model t) (trained-rows t)
                      #:output output
                      #:iteration-range (cons begin end)
                      #:as 'predictions))
           (define from-slice
             (predict slice (trained-rows t) #:output output #:as 'predictions))
           (check-equal? (predictions-shape from-range) (predictions-shape from-slice))
           (check-near (numbers-of from-range) (numbers-of from-slice) 1e-6))))))

  (define (base-score t)
    (define learner (~> t trained-model booster-config string->jsexpr (hash-ref 'learner)))
    (define score
      (~> learner (hash-ref 'learner_model_param) (hash-ref 'base_score) string->number))
    (match (dict-ref (fixture-ref (trained-fixture t) 'params) "objective")
      ['("binary:logistic") (log (/ score (- 1 score)))]
      [_ score]))

  (test-case "two ranges that meet add up to the whole and a base score"
    (for-each-model
     (lambda (t)
       (for ([k (in-range 1 (rounds-of t))])
         (define (margins range)
           (flatten (predict (trained-model t) (trained-rows t)
                             #:output 'margin #:iteration-range range)))
         (check-near (map + (margins (cons 0 k)) (margins (cons k 0)))
                     (map (lambda (whole) (+ whole (base-score t))) (margins '(0 . 0)))
                     1e-5))))))
