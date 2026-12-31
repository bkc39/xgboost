#lang racket/base

;; The predictions that a booster keeps for a DMatrix: after a change of the base
;; margin, a prediction from a part of the rounds, and rounds on another DMatrix.
;; The oracle is a DMatrix that no booster has used.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           rackunit
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "../foreign/array-interface.rkt" f32-array-interface with-array-interfaces)
           (only-in "../foreign/booster/kept-predictions.rkt" train!)
           (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
           (only-in "../foreign/raw.rkt"
                    xgb-booster-refresh-predictions/raw
                    xgb-booster-set-params/raw
                    xgb-booster-train-one-iter/raw)
           "used-matrices.rkt")

  (test-case "every use after a change of the margin starts from the new one"
    (for* ([(kind params) (in-hash kinds)]
           [rounds (in-list '(1 4))])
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
      (first-use! b dtrain)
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

  (test-case "an OS thread follows a change that another one has followed before"
    (define-values (b dm) (train-kind '()))
    (prediction b dm)
    (dmatrix-set-float-info! dm "base_margin" (margin 1))
    (thread-wait (thread (lambda () (prediction b dm)) #:pool 'own))
    (check-as-fresh b dm (matrix '() (margin 1))))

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

  ;; A round may fail after it has changed the kept predictions, as when memory runs out.
  (test-case "a round that fails does not leave predictions behind"
    (define-values (b dm) (train-kind '(("base_score" . "0.5"))))
    (define other (matrix '()))
    (define before (prediction b dm))
    (prediction b other)
    (define (set-first-score! score)
      (define params (format "{\"params\":[[\"base_score\",\"~a\"]]}" score))
      (check-equal? (xgb-booster-set-params/raw b params) 0))
    (define (spoil!)
      (set-first-score! 7)
      (for ([used (in-list (list dm other))])
        (check-equal? (xgb-booster-refresh-predictions/raw b used) 0))
      (set-first-score! 0.5)
      1)
    (check-equal? (train! b dm spoil!) 1)
    (check-equal? (prediction b dm) before)
    (check-equal? (evaluation b other) (evaluation b (matrix '()))))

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
        (first-use! b dm))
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
      (check-exn #rx"^booster-predict: .*base_margin"
                 (lambda () (prediction b dm))))
    (check-exn #rx"^booster-train-one-iter!: .*base_margin"
               (lambda ()
                 (booster-train-one-iter! b 4 dm (margin 1) (make-f32vector 8 1.0))))
    (dmatrix-set-float-info! dm "base_margin" (margin 1))
    (check-as-fresh b dm (matrix '() (margin 1)))
    (check-not-equal? (prediction b dm) plain))

  ;; A round with given gradients adds its tree to what is kept, and only the raw one
  ;; does not predict from all the rounds before it.
  (test-case "XGBoost keeps the predictions for a DMatrix without a margin only"
    (for ([base-margin (in-list (list #f (margin 1)))])
      (define-values (b _dtrain) (train-kind '()))
      (define dm (matrix '() base-margin))
      (prediction b dm #:range '(0 . 2))
      (check-equal? (xgb-booster-train-one-iter/raw b dm 4 (margin 1) (make-f32vector 8 1.0) 8 1)
                    0)
      (define kept? (not (equal? (prediction b dm) (prediction b (matrix '() base-margin)))))
      (check-equal? kept? (not base-margin))))

  (test-case "a margin that is removed leaves nothing in the predictions"
    (for ([params (in-hash-values kinds)])
      (define-values (b dtrain) (train-kind params))
      (dmatrix-set-float-info! dtrain "base_margin" (margin (outputs params)))
      (prediction b dtrain)
      (booster-update-one-iter! b 4 dtrain)
      (dmatrix-set-float-info! dtrain "base_margin" (f32vector))
      (check-as-fresh b dtrain (matrix params))))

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

  ;; Another thread may run in each window of the prediction from a part.
  (test-case "training goes on from all the rounds after a prediction inside one from a part"
    (define-values (trained trained-on) (train-kind absolute-error))
    (define twin (copy-of trained))
    (prediction twin trained-on)
    (step-with-gradients! twin 4 trained-on '())
    (for ([window (in-range 3)])
      (define b (copy-of trained))
      (define dtrain (matrix '()))
      (define windows 0)
      (define (predict-inside)
        (when (= windows window)
          (parameterize ([current-pointer-window-hook void])
            (prediction b dtrain)))
        (set! windows (add1 windows)))
      (parameterize ([current-pointer-window-hook predict-inside])
        (booster-predict b dtrain #:output 'margin #:training? #t #:iteration-range '(0 . 2)))
      (check > windows window)
      (step-with-gradients! b 4 dtrain '())
      (check-equal? (prediction b (matrix '())) (prediction twin (matrix '())))))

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
