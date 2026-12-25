#lang racket/base

;; A base margin that is set on a DMatrix after a booster has used it.  The
;; oracle is a DMatrix that no booster has used, with that margin from the start.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           rackunit
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "../foreign/array-interface.rkt" f32-array-interface with-array-interfaces)
           (only-in "../foreign/raw.rkt" xgb-dmatrix-set-float-info/raw)
           (only-in "fixtures.rkt" prediction-as)
           (only-in "trained-boosters.rkt" regression-features regression-labels train-booster))

  (define three-classes '(("objective" . "multi:softprob") ("num_class" . "3")))

  (define kinds
    (hash "gbtree" '()
          "exact" '(("tree_method" . "exact"))
          "approx" '(("tree_method" . "approx"))
          "2 trees a round" '(("num_parallel_tree" . "2"))
          "3 classes" three-classes
          "multi-output trees" `(("multi_strategy" . "multi_output_tree") ,@three-classes)
          ;; Two boosters drop the same trees in the same round.
          "dart" '(("booster" . "dart") ("rate_drop" . "0.5") ("one_drop" . "1")
                                        ("seed_per_iteration" . "1"))
          ;; Its default updater races between threads.
          "gblinear" '(("booster" . "gblinear") ("updater" . "coord_descent"))))

  (define (outputs params)
    (if (assoc "num_class" params) 3 1))

  (define (labels params)
    (if (assoc "num_class" params)
        (f32vector 0.0 1.0 2.0 0.0 1.0 2.0 0.0 1.0)
        (regression-labels)))

  ;; Another number for each row, output and seed.
  (define (margin n-outputs #:seed [seed 1])
    (list->f32vector (for/list ([i (in-range (* 8 n-outputs))])
                       (/ (exact->inexact (modulo (* (+ i seed) (+ i 3)) 11)) 4.0))))

  (define (matrix params base-margin)
    (define dm (dmatrix-create-from-mat (regression-features) 8 3))
    (dmatrix-set-float-info! dm "label" (labels params))
    (dmatrix-set-float-info! dm "base_margin" base-margin)
    dm)

  (define (train-kind params #:rounds [rounds 4])
    (train-booster #:params params #:rounds rounds #:labels (labels params)))

  (define (prediction b dm #:output [output 'value] #:range [range '(0 . 0)])
    (prediction-as f32vector->list
                   (booster-predict b dm #:output output #:iteration-range range)))

  (define (evaluation b dm)
    (booster-eval-one-iter b 0 (list (cons "data" dm))))

  (define (copy-of b)
    (define copy (booster-create))
    (booster-unserialize-from-bytes! copy (booster-serialize-to-bytes b))
    copy)

  (define-check (check-as-fresh b dm fresh)
    (for ([output (in-list '(value margin))])
      (check-equal? (prediction b dm #:output output) (prediction b fresh #:output output)))
    (check-equal? (evaluation b dm) (evaluation b fresh)))

  (test-case "every use after a change of the margin starts from the new one"
    (for* ([(kind params) (in-hash kinds)]
           [rounds (in-list '(0 4))])
      (define-values (b dtrain) (train-kind params #:rounds rounds))
      (define before (prediction b dtrain))
      (for ([seed (in-list '(1 2 3))]
            [use (in-list (list prediction
                                evaluation
                                (lambda (used dm) (prediction used dm #:output 'margin))))])
        (define new-margin (margin (outputs params) #:seed seed))
        (define fresh (matrix params new-margin))
        (dmatrix-set-float-info! dtrain "base_margin" new-margin)
        (with-check-info (['kind kind] ['rounds rounds] ['use use])
          (check-equal? (use b dtrain) (use b fresh))
          (check-not-equal? (prediction b dtrain) before)
          (check-as-fresh b dtrain fresh)))))

  (test-case "training goes on from the new margin"
    (for* ([(kind params) (in-hash kinds)]
           [rounds (in-list '(0 4))]
           [step! (in-list (list booster-update-one-iter!
                                 (lambda (b iter dm)
                                   (define len (* 8 (outputs params)))
                                   (booster-train-one-iter! b iter dm
                                                            (margin (outputs params) #:seed iter)
                                                            (make-f32vector len 1.0)))))])
      (define-values (b dtrain) (train-kind params #:rounds rounds))
      (prediction b dtrain)
      (define twin (copy-of b))
      (define new-margin (margin (outputs params)))
      (define fresh (matrix params new-margin))
      (dmatrix-set-float-info! dtrain "base_margin" new-margin)
      (with-check-info (['kind kind] ['rounds rounds])
        (for ([iter (in-list (list rounds (add1 rounds)))])
          (step! b iter dtrain)
          (step! twin iter fresh)
          (check-as-fresh b dtrain (matrix params new-margin)))
        (check-true (equal? (booster-save-model-to-bytes b) (booster-save-model-to-bytes twin))))))

  (test-case "each booster that used the DMatrix follows the change"
    (define-values (one dm) (train-kind '()))
    (define two (copy-of one))
    (booster-update-one-iter! two 4 dm)
    (for ([b (in-list (list one two))])
      (prediction b dm))
    (define new-margin (margin 1))
    (dmatrix-set-float-info! dm "base_margin" new-margin)
    (for ([b (in-list (list one two))])
      (check-as-fresh b dm (matrix '() new-margin))))

  (test-case "contributions add up to the margin after a change"
    (define-values (b dm) (train-kind '()))
    (prediction b dm)
    (dmatrix-set-float-info! dm "base_margin" (margin 1))
    (define-values (contributions _shape) (booster-predict b dm #:output 'contribs))
    (define-values (margins _margins-shape) (booster-predict b dm #:output 'margin))
    (for ([r (in-range 8)])
      (check-= (for/sum ([c (in-range 4)]) (f32vector-ref contributions (+ (* 4 r) c)))
               (f32vector-ref margins r)
               1e-3)))

  (test-case "a slice and a reset booster follow the change"
    (define-values (b dm) (train-kind '()))
    (define slice (booster-slice b 1 3))
    (define (check-both base-margin)
      (dmatrix-set-float-info! dm "base_margin" base-margin)
      (check-equal? (prediction slice dm) (prediction b dm #:range '(1 . 3)))
      (check-as-fresh slice dm (matrix '() base-margin))
      (check-as-fresh b dm (matrix '() base-margin)))
    (check-both (margin 1))
    (booster-reset! b)
    (booster-reset! slice)
    (check-both (margin 1 #:seed 2)))

  (test-case "every setter of the margin counts"
    (define-values (b dm) (train-kind '()))
    (define integers (u32vector 3 1 4 1 5 9 2 6))
    (prediction b dm)
    (dmatrix-set-uint-info! dm "base_margin" integers)
    (check-as-fresh b dm (matrix '() (list->f32vector (map exact->inexact
                                                          (u32vector->list integers)))))
    (with-array-interfaces ([json (f32-array-interface (margin 1) '(8))])
      (dmatrix-set-info-from-interface! dm "base_margin" json))
    (check-as-fresh b dm (matrix '() (margin 1))))

  (test-case "a margin that XGBoost refuses is an error until another is set"
    (define-values (b dm) (train-kind '()))
    (define plain (prediction b dm))
    (dmatrix-set-float-info! dm "base_margin" (make-f32vector 16 1.0))
    (for ([_ (in-range 2)])
      (check-exn #rx"^booster-predict: .*Invalid shape of base_margin"
                 (lambda () (prediction b dm))))
    (check-exn #rx"^booster-train-one-iter!: .*Invalid shape of base_margin"
               (lambda ()
                 (booster-train-one-iter! b 4 dm (margin 1) (make-f32vector 8 1.0))))
    (dmatrix-set-float-info! dm "base_margin" (margin 1))
    (check-as-fresh b dm (matrix '() (margin 1)))
    (check-not-equal? (prediction b dm) plain))

  ;; The raw setter is not counted, so what it sets shows only if the booster
  ;; predicts again.
  (test-case "predictions are kept until the margin changes"
    (define-values (b dtrain) (train-kind '()))
    (define set-early (matrix '() (margin 1)))
    (prediction b dtrain)
    (dmatrix-set-float-info! dtrain "base_margin" (margin 1))
    (for ([dm (in-list (list set-early dtrain))])
      (define kept (prediction b dm))
      (check-equal? (xgb-dmatrix-set-float-info/raw dm "base_margin" (margin 1 #:seed 2)) 0)
      (dmatrix-set-float-info! dm "weight" (make-f32vector 8 2.0))
      (check-equal? (prediction b dm) kept)
      (dmatrix-set-float-info! dm "base_margin" (margin 1 #:seed 2))
      (check-not-equal? (prediction b dm) kept)))

  (test-case "a booster does not keep a DMatrix that it used"
    (define-values (trained _dtrain) (train-kind '()))
    (define b (copy-of trained))
    (define used
      (for/list ([_ (in-range 4)])
        (define dm (matrix '() (margin 1)))
        (prediction b dm)
        (dmatrix-set-float-info! dm "base_margin" (margin 1 #:seed 2))
        (prediction b dm)
        (make-weak-box dm)))
    (collect-garbage)
    (collect-garbage)
    (check-true (for/or ([box (in-list used)]) (not (weak-box-value box))))
    (check-true (booster? b))))
