#lang racket/base

;; The prediction functions of `xgboost/foreign`: outputs, shapes, iteration
;; ranges and base margins, with every kind of booster.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/contract/combinator exn:fail:contract:blame?)
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           "../foreign.rkt"
           (only-in "fixtures.rkt" predicted prediction-as)
           (only-in "trained-boosters.rkt"
                    in-place
                    on-data
                    regression-features
                    regression-labels
                    train-booster))

  (define dart '(("booster" . "dart")))
  (define dropping '(("rate_drop" . "0.5") ("one_drop" . "1") ("seed" . "3")))
  (define three-classes
    '(("objective" . "multi:softprob") ("num_class" . "3") ("min_child_weight" . "0")))

  (define (classes? params)
    (and (assoc "num_class" params) #t))

  (define (train-kind params #:rounds [rounds 4])
    (train-booster #:params params
                   #:rounds rounds
                   #:labels (if (classes? params)
                                (f32vector 0.0 1.0 2.0 0.0 1.0 2.0 0.0 1.0)
                                (regression-labels))))

  (define tree-kinds
    (hash "gbtree" '()
          "gbtree of 3 classes" three-classes
          "gbtree of 2 trees a round" '(("num_parallel_tree" . "2") ("subsample" . "0.7"))
          "gbtree of multi-output trees" `(("multi_strategy" . "multi_output_tree")
                                           ,@three-classes)
          "dart" (append dart dropping)
          "dart of 3 classes" (append dart dropping three-classes)))

  (define (check-near got want tolerance)
    (match-define (list values shape) got)
    (match-define (list want-values want-shape) want)
    (check-equal? shape want-shape)
    (check-equal? (length values) (length want-values))
    (for ([v (in-list values)] [w (in-list want-values)])
      (check-= v w tolerance)))

  (define (check-refused problem predict)
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e)
                      (regexp-match? #rx"^booster-predict" (exn-message e))
                      (regexp-match? problem (exn-message e))))
               predict))

  ;; One number for each row and output of the model.
  (define (margin-for params)
    (list->f32vector (for/list ([i (in-range (if (classes? params) 24 8))])
                       (/ (exact->inexact (modulo (* i i) 7)) 4.0))))

  (define (matrix-with-margin margin)
    (define dm (dmatrix-create-from-mat (regression-features) 8 3))
    (dmatrix-set-float-info! dm "base_margin" margin)
    dm)

  (test-case "a margin has one number per row, and is the value of this objective"
    (define-values (b dtrain) (train-booster))
    (define margins (predicted (booster-predict b dtrain #:output 'margin)))
    (check-equal? (f32vector-length margins) 8)
    (check-equal? (f32vector->list margins)
                  (~> b (booster-predict dtrain) predicted f32vector->list)))

  (test-case "leaves are indices, one per row and tree"
    (define-values (b dtrain) (train-booster #:rounds 7))
    (define leaves (~> b (booster-predict dtrain #:output 'leaf) predicted f32vector->list))
    (check-equal? (length leaves) (* 8 7))
    (for ([leaf (in-list leaves)])
      (check-true (>= leaf 0.0))
      (check-equal? leaf (round leaf))))

  (test-case "the contributions of a row add up to its margin"
    (define-values (b dtrain) (train-booster))
    (define contributions (predicted (booster-predict b dtrain #:output 'contribs)))
    (define margins (predicted (booster-predict b dtrain #:output 'margin)))
    (check-equal? (f32vector-length contributions) (* 8 4))
    (for ([r (in-range 8)])
      (define total (for/sum ([c (in-range 4)]) (f32vector-ref contributions (+ (* 4 r) c))))
      (check-= total (f32vector-ref margins r) 1e-3)))

  (test-case "a prediction comes with its shape"
    (define-values (one one-dtrain) (train-kind '()))
    (define-values (three three-dtrain) (train-kind three-classes))
    (for ([(output one-shape three-shape)
           (in-parallel '(value margin contribs approx-contribs interactions leaf)
                        '((8) (8) (8 4) (8 4) (8 4 4) (8 4))
                        '((8 3) (8 3) (8 3 4) (8 3 4) (8 3 4 4) (8 12)))])
      (for ([b (in-list (list one three))]
            [dtrain (in-list (list one-dtrain three-dtrain))]
            [want (in-list (list one-shape three-shape))])
        (define-values (predictions shape) (booster-predict b dtrain #:output output))
        (check-equal? shape want)
        (check-equal? (f32vector-length predictions) (apply * shape)))))

  ;; The DMatrix is the oracle.
  (test-case "an in-place prediction is that of a DMatrix, with every kind of booster"
    (for ([(kind params) (in-hash tree-kinds)])
      (define-values (b dtrain) (train-kind params))
      (define margin (margin-for params))
      (define shifted (matrix-with-margin margin))
      ;; XGBoost sums the weighted trees of dart in another order in place.
      (define tolerance (if (assoc "booster" params) 1e-5 0.0))
      (for* ([output (in-list '(value margin))]
             [range (in-list '((0 . 0) (0 . 1) (0 . 4) (1 . 3) (3 . 4) (2 . 0)))]
             [(layout predict) (in-hash in-place)])
        (define (in-place-prediction base-margin)
          (prediction-as f32vector->list
                         (predict b #:output output #:iteration-range range
                                  #:base-margin base-margin)))
        (define (matrix-prediction dm)
          (prediction-as f32vector->list
                         (booster-predict b dm #:output output #:iteration-range range)))
        (with-check-info (['kind kind] ['output output] ['range range] ['layout layout])
          (define plain (matrix-prediction dtrain))
          (define want (matrix-prediction shifted))
          (check-not-equal? want plain)
          (if (assoc "booster" params)
              (check-refused #rx"a dart booster cannot predict in place with a base_margin"
                             (lambda () (in-place-prediction margin)))
              (check-near (in-place-prediction margin) want tolerance))
          ;; Nothing of the margin is left for the next call.
          (check-near (in-place-prediction #f) plain tolerance)))))

  ;; A dart booster that drops no trees is a gbtree one.
  (test-case "dart predicts as gbtree does, with a base margin on the DMatrix too"
    (for ([params (in-list (list '() three-classes))])
      (define-values (gbtree gbtree-dtrain) (train-kind params))
      (define-values (dart-booster dart-dtrain) (train-kind (append dart params)))
      (define shifted (matrix-with-margin (margin-for params)))
      (for* ([output (in-list '(value margin contribs approx-contribs interactions
                                      approx-interactions leaf))]
             [range (in-list '((0 . 0) (0 . 2) (0 . 4) (1 . 3)))]
             #:when (or (zero? (car range)) (memq output '(value margin)))
             [dms (in-list (list (cons gbtree-dtrain dart-dtrain) (cons shifted shifted)))])
        (define (prediction b dm)
          (prediction-as f32vector->list
                         (booster-predict b dm #:output output #:iteration-range range)))
        (with-check-info (['output output] ['range range])
          (check-near (prediction dart-booster (cdr dms)) (prediction gbtree (car dms)) 1e-5)))))

  (test-case "a dart booster without rounds is refused in place"
    (define-values (b dtrain) (train-booster #:params `(,@dart ("base_score" . "0.25")) #:rounds 0))
    ;; XGBoost would return what this leaves in the booster's buffer.
    (define margin (margin-for '()))
    (check-equal? (~> b (booster-predict (matrix-with-margin margin)) predicted f32vector->list)
                  (f32vector->list margin))
    (for ([predict (in-hash-values in-place)])
      (check-refused #rx"a dart booster without rounds cannot predict in place"
                     (lambda () (predict b))))
    (check-equal? (~> b (booster-predict dtrain) predicted f32vector->list)
                  (for/list ([_ (in-range 8)]) 0.25)))

  (test-case "a base margin of the wrong length is refused"
    (define-values (b _dtrain) (train-booster #:rounds 2))
    (for* ([(layout predict) (in-hash in-place)]
           [len (in-list '(0 1 7 9))])
      (with-check-info (['layout layout])
        (check-refused (format "base_margin has length ~a, but there are 8 rows" len)
                       (lambda () (predict b #:base-margin (make-f32vector len 1.0))))))
    (for ([predict (in-hash-values in-place)])
      (check-exn #rx"Invalid shape of base_margin"
                 (lambda () (predict b #:base-margin (make-f32vector 16 1.0))))))

  (define-check (check-blamed problem predict)
    (check-exn (lambda (e)
                 (and (exn:fail:contract:blame? e) (regexp-match? problem (exn-message e))))
               predict))

  (test-case "the contract refuses a base margin that does not fit the rows"
    (define-values (b _dtrain) (train-booster #:rounds 2))
    (for* ([predict (in-hash-values in-place)]
           [len (in-list '(0 7 9))])
      (check-blamed (format "base_margin has length ~a, but there are 8 rows" len)
                    (lambda () (predict b #:base-margin (make-f32vector len 1.0)))))
    (for ([predict (in-list (list (on-data booster-predict-from-csr
                                           (u64vector 0) (u32vector) (f32vector) 3)
                                  (on-data booster-predict-from-columnar
                                           (for/list ([_ (in-range 3)]) (f32vector)))))])
      (check-equal? (f32vector-length (predicted (predict b #:base-margin (f32vector)))) 0)
      (check-blamed #rx"base_margin has length 1, but there are 0 rows"
                    (lambda () (predict b #:base-margin (f32vector 1.0))))))

  (test-case "the contract refuses a prediction without columns"
    (define-values (b _dtrain) (train-booster #:rounds 2))
    (check-blamed #rx"non-empty-listof" (lambda () (booster-predict-from-columnar b '()))))

  (test-case "the missing value may be an exact number"
    (define-values (b _dtrain) (train-booster))
    (for ([(layout predict) (in-hash in-place)])
      (define (prediction missing)
        (prediction-as f32vector->list (predict b #:missing missing)))
      (with-check-info (['layout layout])
        (check-equal? (prediction 2) (prediction 2.0))
        (check-not-equal? (prediction 2) (prediction +nan.0)))))

  (define every-kind
    (hash-set tree-kinds "gblinear" '(("booster" . "gblinear"))))

  (test-case "a range that is empty or past the last round is refused"
    (for ([params (in-hash-values every-kind)])
      (define-values (b dtrain) (train-kind params))
      ;; XGBoost keeps 32 bits: two of the ends are -1 and 1 to it.
      (for* ([predict (in-list (cons (on-data booster-predict dtrain) (hash-values in-place)))]
             [range (in-list `((4 . 4) (3 . 3) (4 . 0) (3 . 1) (0 . 5) (5 . 0) (1000000000 . 0)
                               (0 . ,(sub1 (expt 2 32))) (0 . ,(add1 (expt 2 32)))
                               (,(sub1 (expt 2 32)) . 2) (0 . ,(sub1 (expt 2 64)))))])
        (check-refused (format "iteration range [(]~a, ~a[)] is empty or past the last of 4 "
                               (car range) (cdr range))
                       (lambda () (predict b #:iteration-range range))))
      (check-refused #rx"contract violation"
                     (lambda ()
                       (booster-predict b dtrain #:iteration-range (cons 0 (expt 2 64)))))))

  (test-case "contributions, interactions and leaves begin at the first round"
    (for ([params (in-hash-values (hash-remove tree-kinds "gbtree of multi-output trees"))])
      (define-values (b dtrain) (train-kind params))
      (for ([output (in-list '(contribs approx-contribs interactions approx-interactions leaf))])
        (define (prediction range)
          (prediction-as f32vector->list
                         (booster-predict b dtrain #:output output #:iteration-range range)))
        (check-not-equal? (prediction '(0 . 2)) (prediction '(0 . 0)))
        (for ([range (in-list '((2 . 4) (2 . 0)))])
          (check-refused #rx"iteration range [(]2, [04][)] does not begin at 0"
                         (lambda () (prediction range)))))))

  (test-case "gblinear predicts with all its rounds, and not in place"
    (define-values (b dtrain) (train-kind '(("booster" . "gblinear"))))
    (for ([output (in-list '(value margin contribs))])
      (define (prediction range)
        (prediction-as f32vector->list
                       (booster-predict b dtrain #:output output #:iteration-range range)))
      (check-equal? (prediction '(0 . 4)) (prediction '(0 . 0)))
      (check-refused #rx"leaves out some of the 4 rounds, which a gblinear booster cannot"
                     (lambda () (prediction '(0 . 2)))))
    (for ([predict (in-hash-values in-place)])
      (check-exn #rx"Inplace predict is not supported" (lambda () (predict b)))))

  (test-case "only values and margins are predicted in place"
    (define-values (b _dtrain) (train-booster))
    (for* ([predict (in-hash-values in-place)]
           [output (in-list '(contribs approx-contribs interactions approx-interactions leaf))])
      (check-refused #rx"needs a DMatrix; only values and margins are predicted in place"
                     (lambda () (predict b #:output output)))))

  (test-case "two ranges that meet add up to the whole and a base score"
    (define-values (b dtrain) (train-booster #:params '(("base_score" . "0.5")) #:rounds 20))
    (define (over range)
      (~> b (booster-predict dtrain #:iteration-range range) predicted f32vector->list))
    (define all (over '(0 . 0)))
    (check-equal? (over '(0 . 20)) all)
    (check-not-equal? (over '(0 . 1)) all)
    (for ([head (in-list (over '(0 . 8)))]
          [tail (in-list (over '(8 . 20)))]
          [whole (in-list all)])
      (check-= (+ head tail) (+ whole 0.5) 1e-4)))

  (test-case "#:training? drops trees of a dart booster"
    (define-values (b dtrain)
      (train-booster #:params `(,@dart ("rate_drop" . "0.9") ("one_drop" . "1") ("seed" . "3"))
                     #:rounds 6))
    (define (margins training?)
      (~> b
          (booster-predict dtrain #:output 'margin #:training? training?)
          predicted
          f32vector->list))
    (check-equal? (margins #f) (margins #f))
    (check-not-equal? (margins #t) (margins #f))))
