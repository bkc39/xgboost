#lang racket/base

;; The predictions that a booster keeps for a DMatrix: after a change of the base
;; margin, a prediction from a part of the rounds, and rounds on another DMatrix.
;; The oracle is a DMatrix that no booster has used.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/file make-temporary-file)
           rackunit
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "../foreign/array-interface.rkt" f32-array-interface with-array-interfaces)
           (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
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

  (define (matrix params [base-margin #f])
    (define dm (dmatrix-create-from-mat (regression-features) 8 3))
    (dmatrix-set-float-info! dm "label" (labels params))
    (when base-margin
      (dmatrix-set-float-info! dm "base_margin" base-margin))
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

  (define (update! b iter dm _params)
    (booster-update-one-iter! b iter dm))

  (define (step-with-gradients! b iter dm params)
    (define grad (margin (outputs params) #:seed iter))
    (booster-train-one-iter! b iter dm grad (make-f32vector (f32vector-length grad) 1.0)))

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
           [step! (in-list (list update! step-with-gradients!))])
      (define-values (b dtrain) (train-kind params #:rounds rounds))
      (prediction b dtrain)
      (define twin (copy-of b))
      (define new-margin (margin (outputs params)))
      (define fresh (matrix params new-margin))
      (dmatrix-set-float-info! dtrain "base_margin" new-margin)
      (with-check-info (['kind kind] ['rounds rounds])
        (for ([iter (in-list (list rounds (add1 rounds)))])
          (step! b iter dtrain params)
          (step! twin iter fresh params)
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

  ;; The windows in a setter are where another thread may run.
  (test-case "a use while the margin is set, before it is there or after, does not hide it"
    (define integers (u32vector 3 1 4 1 5 9 2 6))
    (define as-floats (list->f32vector (map exact->inexact (u32vector->list integers))))
    (define setters
      (list (lambda (dm)
              (dmatrix-set-float-info! dm "base_margin" as-floats))
            (lambda (dm)
              (dmatrix-set-uint-info! dm "base_margin" integers))
            (lambda (dm)
              (with-array-interfaces ([json (f32-array-interface as-floats '(8))])
                (dmatrix-set-info-from-interface! dm "base_margin" json)))))
    (for* ([set-margin! (in-list setters)]
           [after? (in-list '(#f #t))])
      (define-values (b dm) (train-kind '()))
      (dmatrix-set-float-info! dm "base_margin" (margin 1))
      (define old (prediction b dm))
      (define new (prediction b (matrix '() as-floats)))
      (define uses 0)
      (define (use)
        (parameterize ([current-pointer-window-hook void])
          (define there?
            (equal? (f32vector->list (dmatrix-get-float-info dm "base_margin"))
                    (f32vector->list as-floats)))
          (when (eq? there? after?)
            (set! uses (add1 uses))
            (check-equal? (prediction b dm) (if there? new old)))))
      (parameterize ([current-pointer-window-hook use])
        (set-margin! dm))
      (check > uses 0)
      (check-equal? (prediction b dm) new)))

  (test-case "every evaluation set follows a change of its margin"
    (define-values (b one) (train-kind '()))
    (define two (matrix '()))
    (define (evaluate . dms)
      (booster-eval-one-iter b 0 (map cons '("one" "two") dms)))
    (evaluate one two)
    (dmatrix-set-float-info! two "base_margin" (margin 1))
    (check-equal? (evaluate one two) (evaluate (matrix '()) (matrix '() (margin 1)))))

  (define (native-calls thunk)
    (define calls 0)
    (parameterize ([current-pointer-window-hook (lambda () (set! calls (add1 calls)))])
      (thunk))
    calls)

  (test-case "only a change of the margin costs a native call"
    (define-values (b _dtrain) (train-kind '()))
    (define dm (matrix '() (margin 1)))
    (define (update)
      (booster-update-one-iter! b 4 dm))
    (define uses
      (list (lambda () (prediction b dm)) (lambda () (evaluation b dm)) update))
    (check-equal? (native-calls (car uses)) 1)
    (for ([use (in-list uses)])
      (check-equal? (native-calls use) 1)
      (dmatrix-set-float-info! dm "weight" (make-f32vector 8 2.0))
      (check-equal? (native-calls use) 1)
      (dmatrix-set-float-info! dm "base_margin" (margin 1))
      (check-equal? (native-calls use) 2)
      (check-equal? (native-calls use) 1)))

  (test-case "given gradients with a margin of the wrong shape are an error"
    (for* ([(kind params) (in-hash kinds)]
           [rounds (in-list '(0 4))]
           [used? (in-list '(#f #t))])
      (define-values (b _dtrain) (train-kind params #:rounds rounds))
      (define dm (matrix params))
      (when used?
        (prediction b dm))
      (dmatrix-set-float-info! dm "base_margin" (make-f32vector 16 1.0))
      (with-check-info (['kind kind] ['rounds rounds] ['used? used?])
        (check-exn #rx"^booster-train-one-iter!: .*base_margin"
                   (lambda () (step-with-gradients! b rounds dm params)))
        (check-equal? (booster-boosted-rounds b) rounds))))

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

  ;; A gblinear booster refuses a part of its rounds.
  (define tree-kinds
    (hash-remove kinds "gblinear"))

  (define parts '((0 . 2) (1 . 3) (3 . 0)))

  (test-case "a prediction from a part of the rounds changes no later use"
    (for* ([(kind params) (in-hash tree-kinds)]
           [part (in-list parts)]
           [output (in-list '(value margin))])
      (define-values (b dtrain) (train-kind params))
      (define fresh (matrix params))
      (define (use-part)
        (prediction b dtrain #:output output #:range part))
      (with-check-info (['kind kind] ['part part] ['output output])
        (for ([use (in-list (list prediction
                                  (lambda (used dm) (prediction used dm #:output 'margin))
                                  evaluation))])
          (use-part)
          (check-equal? (use b dtrain) (use b fresh)))
        (check-equal? (use-part) (prediction b fresh #:output output #:range part)))))

  (test-case "training goes on from all the rounds after a prediction from a part"
    (for* ([(kind params) (in-hash tree-kinds)]
           [part (in-list parts)]
           [output (in-list '(value margin))]
           [step! (in-list (list update! step-with-gradients!))])
      (define-values (b dtrain) (train-kind params))
      (define twin (copy-of b))
      (define twin-train (matrix params))
      (with-check-info (['kind kind] ['part part] ['output output] ['step step!])
        (for ([iter (in-range 4 7)])
          (prediction b dtrain)
          (prediction b dtrain #:output output #:range part)
          (prediction twin twin-train)
          (step! b iter dtrain params)
          (step! twin iter twin-train params))
        (check-as-fresh b dtrain (matrix params))
        (check-true (equal? (booster-save-model-to-bytes b) (booster-save-model-to-bytes twin))))))

  ;; Its leaves are quantiles of the labels less the kept predictions, so these
  ;; also show in the trees of a dart booster, which never predicts from them.
  (define absolute-error '(("objective" . "reg:absoluteerror") ("base_score" . "0.5")))

  (define quantile-error
    '(("objective" . "reg:quantileerror") ("quantile_alpha" . "0.3") ("base_score" . "0.5")))

  (test-case "leaves that an objective fits follow the margin"
    (for* ([params (in-list (list absolute-error quantile-error))]
           [step! (in-list (list update! step-with-gradients!))])
      (define-values (b dtrain) (train-kind params))
      (prediction b dtrain)
      (define twin (copy-of b))
      (define fresh (matrix params (margin 1)))
      (prediction twin fresh)
      (dmatrix-set-float-info! dtrain "base_margin" (margin 1))
      (step! b 4 dtrain params)
      (step! twin 4 fresh params)
      (check-as-fresh b dtrain (matrix params (margin 1)))
      (check-equal? (prediction b (matrix params)) (prediction twin (matrix params)))))

  (test-case "the leaves of a round with given gradients come from all the rounds"
    (for* ([kind (in-list '("gbtree" "approx" "dart"))]
           [part (in-list parts)])
      (define params (append absolute-error (hash-ref kinds kind)))
      (define-values (b dtrain) (train-kind params))
      (define twin (copy-of b))
      (define twin-train (matrix params))
      (prediction b dtrain #:range part)
      (prediction twin twin-train)
      (step-with-gradients! b 4 dtrain params)
      (step-with-gradients! twin 4 twin-train params)
      (with-check-info (['kind kind] ['part part])
        (check-equal? (prediction b (matrix params)) (prediction twin (matrix params))))))

  (test-case "given gradients train on a DMatrix that has no predictions"
    (for* ([kind (in-list '("gbtree" "approx" "dart"))]
           [rounds (in-list '(0 4))])
      (define params (append quantile-error (hash-ref kinds kind)))
      (define-values (b _dtrain) (train-kind params #:rounds rounds))
      (define twin (copy-of b))
      (define unused (matrix params))
      (define used (matrix params))
      (prediction twin used)
      (step-with-gradients! b rounds unused params)
      (step-with-gradients! twin rounds used params)
      (with-check-info (['kind kind] ['rounds rounds])
        (check-as-fresh b unused (matrix params))
        (check-equal? (prediction b (matrix params)) (prediction twin (matrix params))))))

  (define (load-saved! b)
    (define path (make-temporary-file "~a.ubj"))
    (dynamic-wind void
                  (lambda ()
                    (booster-save-model! b (path->string path))
                    (booster-load-model! b (path->string path)))
                  (lambda () (delete-file path))))

  (test-case "given gradients train where XGBoost has forgotten the predictions"
    (for ([forget! (in-list (list booster-reset!
                                  load-saved!
                                  (lambda (b)
                                    (booster-load-model-from-bytes! b (booster-save-model-to-bytes b)))
                                  (lambda (b)
                                    (booster-unserialize-from-bytes! b (booster-serialize-to-bytes b)))))])
      (define-values (b dtrain) (train-kind absolute-error))
      (prediction b dtrain)
      (forget! b)
      (define twin (copy-of b))
      (define twin-train (matrix absolute-error))
      (prediction twin twin-train)
      (step-with-gradients! b 4 dtrain absolute-error)
      (step-with-gradients! twin 4 twin-train absolute-error)
      (check-equal? (prediction b (matrix '())) (prediction twin (matrix '())))))

  (test-case "given gradients train on two DMatrices in turn"
    (for ([params (in-hash-values tree-kinds)])
      (define-values (b one) (train-kind params))
      (define two (matrix params))
      (prediction b one)
      (evaluation b two)
      (for ([iter (in-range 4 10)]
            [dm (in-cycle (list one two two one))])
        (step-with-gradients! b iter dm params))
      (for ([dm (in-list (list one two))])
        (check-as-fresh b dm (matrix params)))))

  (test-case "given gradients follow an update by an updater that keeps nothing"
    (define-values (b dtrain) (train-kind (hash-ref kinds "exact")))
    (prediction b dtrain)
    (booster-update-one-iter! b 4 dtrain)
    (booster-set-param! b "tree_method" "hist")
    (step-with-gradients! b 5 dtrain '())
    (check-as-fresh b dtrain (matrix '())))

  ;; Without a seed for each round, two trainings draw the same trees only if the
  ;; draws of each are as many.
  (define dropping
    (hash "gbtree" '()
          "dart" '(("booster" . "dart") ("rate_drop" . "0.5") ("one_drop" . "1") ("seed" . "5"))))

  ;; The gradients of reg:absoluteerror.  Its leaves come from the predictions
  ;; without the trees that a dart booster has dropped.
  (define (signs predictions)
    (list->f32vector (for/list ([p (in-list (f32vector->list predictions))]
                                [label (in-list (f32vector->list (regression-labels)))])
                       (if (> p label) 1.0 -1.0))))

  (test-case "given gradients of the objective after a prediction for training"
    (for ([kind (in-list '("gbtree" "dart"))])
      (define params (append absolute-error (hash-ref dropping kind)))
      (define-values (built-in _dtrain) (train-kind params #:rounds 8))
      (define-values (b dtrain) (train-kind params #:rounds 0))
      (for ([iter (in-range 8)])
        (define-values (predictions _shape)
          (booster-predict b dtrain #:output 'margin #:training? #t))
        (check-equal? (native-calls
                       (lambda ()
                         (booster-train-one-iter! b iter dtrain
                                                  (signs predictions)
                                                  (make-f32vector 8 1.0))))
                      1))
      (check-equal? (prediction b (matrix params)) (prediction built-in (matrix params)) kind)))

  (test-case "a prediction for training counts only as the last use, of all rounds, in one thread"
    (define params (append absolute-error (hash-ref kinds "dart")))
    (define (calls-of-round b dtrain)
      (native-calls (lambda () (step-with-gradients! b 5 dtrain params))))
    (let-values ([(b dtrain) (train-kind params)])
      (booster-predict b dtrain #:training? #t #:iteration-range '(0 . 2))
      (check-equal? (calls-of-round b dtrain) 2)
      (thread-wait (thread (lambda () (booster-predict b dtrain #:training? #t))))
      (check-equal? (calls-of-round b dtrain) 2))
    (define other (matrix params))
    (for ([then! (in-list (list booster-reset!
                                (lambda (b) (prediction b other))
                                (lambda (b) (booster-update-one-iter! b 4 other))))])
      (define-values (b dtrain) (train-kind params))
      (booster-predict b dtrain #:training? #t)
      (then! b)
      (check-equal? (calls-of-round b dtrain) 2)))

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
