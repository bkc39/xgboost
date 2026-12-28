#lang racket/base

;; A prediction needs one native call when the booster knows how many values a row
;; has, and a prediction for training never needs a second one: XGBoost draws the
;; trees that a dart booster drops in each.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/dict in-dict)
           (only-in racket/file make-temporary-file)
           (only-in racket/match match-define)
           (only-in racket/sequence in-slice)
           rackunit
           "../foreign.rkt"
           (only-in (submod "../foreign.rkt" unsafe) dmatrix-set-info-from-interface!)
           (only-in "../foreign/array-interface.rkt" f32-array-interface with-array-interfaces)
           (only-in "../foreign/structs.rkt" booster-impl-widths)
           (only-in "fixtures.rkt" predicted)
           (only-in "trained-boosters.rkt"
                    in-place
                    regression-features
                    regression-labels
                    train-booster)
           (only-in "used-matrices.rkt" native-calls))

  (define classes 3)

  (define class-labels
    (f32vector 0.0 1.0 2.0 0.0 1.0 2.0 0.0 1.0))

  (define (class-params [objective "multi:softprob"] [n classes])
    `(("objective" . ,objective) ("num_class" . ,(number->string n)) ("min_child_weight" . "0")))

  (define dart
    '(("booster" . "dart") ("rate_drop" . "0.4") ("one_drop" . "1") ("seed" . "5")))

  (define (train-classes #:params [params '()] #:rounds [rounds 4])
    (train-booster #:params (append (class-params) params) #:rounds rounds #:labels class-labels))

  (define (values-in b dm #:output [output 'margin] #:training? [training? #f])
    (f32vector-length (predicted (booster-predict b dm #:output output #:training? training?))))

  (define (predict-calls b dm #:output [output 'margin] #:training? [training? #f])
    (native-calls (lambda () (booster-predict b dm #:output output #:training? training?))))

  ;; The gradients of multi:softprob, as XGBoost computes them.
  (define (softmax-gradients margins)
    (for*/lists (gradients hessians #:result (values (list->f32vector gradients)
                                                     (list->f32vector hessians)))
                ([(row label) (in-parallel (in-slice classes (f32vector->list margins))
                                           (in-list (f32vector->list class-labels)))]
                 [total (in-value (apply + (map exp row)))]
                 [(margin class) (in-parallel row classes)])
      (define p (/ (exp margin) total))
      (values (- p (if (= class label) 1.0 0.0))
              (abs (- p (if (= class label) 1.0 0.0))))))

  (test-case "given gradients of the objective train the model that it trains"
    (for* ([kind (in-list (list '() dart (append dart '(("sample_type" . "weighted")))))]
           [params (in-value (cons '("base_score" . "0.5") kind))])
      (define-values (built-in dtrain) (train-classes #:params params #:rounds 8))
      (define-values (b own-train) (train-classes #:params params #:rounds 0))
      (for ([iter (in-range 8)])
        (define margins
          (predicted (booster-predict b own-train #:output 'margin #:training? #t)))
        (define-values (gradients hessians) (softmax-gradients margins))
        (booster-train-one-iter! b iter own-train gradients hessians))
      (with-check-info (['params params])
        (for ([expected (in-list (f32vector->list
                                  (predicted (booster-predict built-in dtrain #:output 'margin))))]
              [actual (in-list (f32vector->list
                                (predicted (booster-predict b own-train #:output 'margin))))])
          (check-= actual expected 1e-5)))))

  (test-case "a booster remembers how many values a row has"
    (define-values (b dtrain) (train-classes))
    (for ([output (in-list '(value margin contribs interactions))])
      (with-check-info (['output output])
        (define first-values (values-in b dtrain #:output output))
        (check-equal? (predict-calls b dtrain #:output output) 1)
        (check-equal? (values-in b dtrain #:output output) first-values))))

  ;; A row has a leaf for each tree of the range.
  (test-case "a prediction of leaves takes the memory of its own rounds"
    (define-values (b dtrain) (train-booster #:rounds 1000))
    (check-equal? (values-in b dtrain #:output 'leaf) 8000)
    (define rows 100000)
    (define many (dmatrix-create-from-mat (make-f32vector (* 3 rows) 1.0) rows 3))
    (define before (current-memory-use 'cumulative))
    (define leaves
      (predicted (booster-predict b many #:output 'leaf #:iteration-range '(0 . 1))))
    (check-equal? (f32vector-length leaves) rows)
    (check < (- (current-memory-use 'cumulative) before) (* 40 rows)))

  (test-case "predictions in place remember it too"
    (for ([(layout predict) (in-hash in-place)])
      (define-values (one-output _one) (train-booster))
      (define-values (b _dtrain) (train-classes))
      (predict b)
      (check-equal? (native-calls (lambda () (predict b)))
                    (native-calls (lambda () (predict one-output)))
                    layout)))

  (test-case "one output needs one native call from the start"
    (define-values (b dtrain) (train-booster))
    (for ([output (in-list '(value margin))])
      (check-equal? (predict-calls b dtrain #:output output) 1)
      (check-equal? (predict-calls b dtrain #:output output #:training? #t) 1)))

  ;; The number of outputs has several sources in XGBoost.
  (test-case "a prediction for training fits the first time"
    (define two-targets (list->f32vector (for/list ([i (in-range 16)]) (exact->inexact i))))
    (define alphas '(("objective" . "reg:quantileerror") ("quantile_alpha" . "[0.1, 0.5, 0.7, 0.9]")))
    (define trees '(("multi_strategy" . "multi_output_tree")))
    (for* ([setup (in-list (list (list '() (regression-labels) 1 1)
                                 (list (class-params) class-labels 3 3)
                                 (list (append trees (class-params)) class-labels 3 3)
                                 (list (class-params "multi:softmax") class-labels 1 3)
                                 (list alphas (regression-labels) 4 4)
                                 (list '() two-targets 2 2)
                                 (list trees two-targets 2 2)))]
           [rounds (in-list '(0 2))]
           [output (in-list '(value margin))])
      (match-define (list params labels n-values n-margins) setup)
      (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
      (with-array-interfaces ([json (f32-array-interface
                                     labels
                                     (list 8 (quotient (f32vector-length labels) 8)))])
        (dmatrix-set-info-from-interface! dtrain "label" json))
      (define b (booster-create (list dtrain)))
      (booster-set-params! b (cons '("verbosity" . "0") params))
      (for ([iter (in-range rounds)])
        (booster-update-one-iter! b iter dtrain))
      (with-check-info (['params params] ['rounds rounds] ['output output])
        ;; Two calls read the config, which before the first prediction has the number of
        ;; classes, but not that of the quantiles or targets.
        (check-equal? (predict-calls b dtrain #:output output #:training? #t)
                      (if (and (zero? rounds) (> n-margins 1) (not (assoc "num_class" params))) 5 3))
        (for ([rate (in-list '("eta" "learning_rate"))])
          (booster-set-param! b rate "0.2")
          (check-equal? (predict-calls b dtrain #:output output #:training? #t) 1))
        (check-equal? (values-in b dtrain #:output output #:training? #t)
                      (* 8 (if (eq? output 'value) n-values n-margins))))))

  (test-case "a prediction for training is an error rather than a second native call"
    (define-values (b dtrain) (train-classes))
    (hash-set! (booster-impl-widths b) 'margin 1)
    ;; One for the number of rounds.
    (check-equal?
     (native-calls
      (lambda ()
        (check-exn #rx"^booster-predict: expected at most 1 values for each row"
                   (lambda () (booster-predict b dtrain #:output 'margin #:training? #t)))))
     2))

  ;; XGBoost counts them in the second prediction for training, in which it may draw
  ;; random numbers only once.
  (test-case "the outputs of a booster that was made without its DMatrix"
    (define params
      (append dart '(("skip_drop" . "0.5") ("num_feature" . "3") ("objective" . "reg:quantileerror")
                                           ("quantile_alpha" . "[0.2, 0.5, 0.8]"))))
    (define (train cache?)
      (define-values (_booster dtrain) (train-booster #:rounds 0))
      (define b (booster-create (if cache? (list dtrain) '())))
      (booster-set-params! b params)
      (check-equal? (values-in b dtrain #:training? #t) 24)
      (for/list ([iter (in-range 8)])
        (define margins
          (f32vector->list (predicted (booster-predict b dtrain #:output 'margin #:training? #t))))
        (check-equal? (length margins) 24)
        (define gradients
          (list->f32vector (for/list ([m (in-list margins)]
                                      [i (in-naturals)])
                             (- m (remainder i 7)))))
        (booster-train-one-iter! b iter dtrain gradients (make-f32vector 24 1.0))
        margins))
    (check-equal? (train #f) (train #t)))

  (test-case "labels of more targets are refused once a prediction for training has begun the model"
    (define-values (b dtrain) (train-booster #:rounds 0))
    (check-equal? (values-in b dtrain #:training? #t) 8)
    (with-array-interfaces ([json (f32-array-interface (make-f32vector 16 1.0) '(8 2))])
      (dmatrix-set-info-from-interface! dtrain "label" json))
    (check-exn #rx"Inconsistent number of targets" (lambda () (values-in b dtrain #:training? #t))))

  (define (load-saved! b source)
    (define path (make-temporary-file "~a.ubj"))
    (dynamic-wind void
                  (lambda ()
                    (booster-save-model! source (path->string path))
                    (booster-load-model! b (path->string path)))
                  (lambda () (delete-file path))))

  (test-case "loading changes the number of values"
    (define-values (wide _wide-train)
      (train-booster #:params (class-params "multi:softprob" 5) #:rounds 1 #:labels class-labels))
    (for* ([load! (in-list (list load-saved!
                                 (lambda (b source)
                                   (booster-load-model-from-bytes!
                                    b (booster-save-model-to-bytes source)))
                                 (lambda (b source)
                                   (booster-unserialize-from-bytes!
                                    b (booster-serialize-to-bytes source)))))]
           [training? (in-list '(#f #t))])
      (define-values (b dtrain) (train-classes #:rounds 1))
      (check-equal? (values-in b dtrain #:training? training?) 24)
      (load! b wide)
      (check-equal? (values-in b dtrain #:training? training?) 40)))

  (test-case "a parameter changes the number of values, and a slice or a reset does not"
    (define-values (b dtrain)
      (train-booster #:params (class-params "multi:softmax") #:labels class-labels))
    (define (training-values booster)
      (values-in booster dtrain #:output 'value #:training? #t))
    (check-equal? (training-values b) 8)
    (booster-set-param! b "objective" "multi:softprob")
    (check-equal? (training-values b) 24)
    (check-equal? (training-values (booster-slice b 0 2)) 24)
    (booster-reset! b)
    (check-equal? (training-values b) 24)))
