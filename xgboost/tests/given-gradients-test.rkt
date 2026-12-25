#lang racket/base

;; A round with given gradients starts from the predictions that the booster keeps
;; for the DMatrix, if they are of all the rounds, and else from new ones.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/file make-temporary-file)
           (only-in racket/list count last)
           rackunit
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "trained-boosters.rkt" regression-labels)
           "used-matrices.rkt")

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

  (define (predict-for-training b dm)
    (define-values (predictions _shape)
      (booster-predict b dm #:output 'margin #:training? #t))
    predictions)

  (define others
    (for/list ([_ (in-range 70)])
      (matrix '())))

  (define (refuse-round b dtrain len)
    (define gradients (make-f32vector len 1.0))
    (when (positive? (booster-boosted-rounds b))
      (check-exn #rx"^booster-train-one-iter!: .*gradient"
                 (lambda () (booster-train-one-iter! b 9 dtrain gradients gradients)))))

  ;; None of these changes the predictions that are kept for a DMatrix, so the
  ;; model is the one that the objective trains.
  (define between
    (hash "nothing" void
          "another DMatrix is evaluated" (lambda (b _dtrain) (evaluation b (car others)))
          "another DMatrix is predicted" (lambda (b _dtrain) (prediction b (car others)))
          "a part for another DMatrix"
          (lambda (b _dtrain)
            (when (> (booster-boosted-rounds b) 1)
              (prediction b (car others) #:range '(0 . 1))))
          "the margin of another DMatrix"
          (lambda (b _dtrain)
            (prediction b (car others))
            (dmatrix-set-float-info! (car others) "base_margin" (margin 1))
            (prediction b (car others)))
          "contributions" (lambda (b dtrain) (prediction b dtrain #:output 'contribs))
          "a parameter" (lambda (b _dtrain) (booster-set-param! b "max_depth" "6"))
          "a learning rate" (lambda (b _dtrain) (booster-set-param! b "eta" "0.3"))
          "a refused prediction"
          (lambda (b _dtrain)
            (check-exn exn:fail? (lambda () (prediction b (car others) #:range '(0 . 99)))))
          "a refused round" (lambda (b dtrain) (refuse-round b dtrain 7))
          "a refused round for two outputs" (lambda (b dtrain) (refuse-round b dtrain 16))
          "another thread"
          (lambda (b _dtrain) (thread-wait (thread (lambda () (prediction b (car others))))))))

  (test-case "given gradients of the objective after a prediction for training"
    (for* ([kind (in-list '("gbtree" "dart"))]
           [(what use!) (in-hash between)])
      (define params (append absolute-error (hash-ref dropping kind)))
      (define-values (built-in _dtrain) (train-kind params #:rounds 8))
      (define-values (b dtrain) (train-kind params #:rounds 0))
      (for ([iter (in-range 8)])
        (define gradients (signs (predict-for-training b dtrain)))
        (use! b dtrain)
        (booster-train-one-iter! b iter dtrain gradients (make-f32vector 8 1.0)))
      (with-check-info (['kind kind] ['between what])
        (check-equal? (prediction b (matrix params)) (prediction built-in (matrix params))))))

  (test-case "given gradients of the objective after the predictions for many other DMatrices"
    (define params (append absolute-error (hash-ref dropping "dart")))
    (define-values (built-in _dtrain) (train-kind params #:rounds 10))
    (define (evaluate-new b release!)
      (for ([_ (in-range 12)])
        (define dm (matrix '()))
        (evaluation b dm)
        (release! dm)))
    (for ([(what use!)
           (in-hash (hash "in use" (lambda (b) (evaluation b (car others)))
                          "freed" (lambda (b) (evaluate-new b dmatrix-free!))
                          "collected" (lambda (b)
                                        (evaluate-new b void)
                                        (collect-garbage))))])
      (define-values (b dtrain) (train-kind params #:rounds 0))
      (for ([other (in-list (cdr others))])
        (prediction b other))
      (for ([iter (in-range 10)])
        (define gradients (signs (predict-for-training b dtrain)))
        (use! b)
        (booster-train-one-iter! b iter dtrain gradients (make-f32vector 8 1.0)))
      (check-equal? (prediction b (matrix params)) (prediction built-in (matrix params)) what)))

  ;; XGBoost predicts from each tree of a dart booster again.
  (test-case "given gradients cost no prediction where the kept ones are complete"
    (define params (append absolute-error (hash-ref kinds "dart")))
    (define (calls-after! use!)
      (define-values (b dtrain) (train-kind params))
      (predict-for-training b dtrain)
      (use! b dtrain)
      (native-calls (lambda () (step-with-gradients! b 5 dtrain params))))
    (for ([(what use!) (in-hash (hash-remove between "a parameter"))])
      (check-equal? (calls-after! use!) 1 what))
    (for ([use! (in-list (list prediction
                               evaluation
                               (lambda (b dtrain) (prediction b dtrain #:output 'margin))))])
      (check-equal? (calls-after! use!) 1))
    (for ([(what use!)
           (in-hash
            (hash "a part" (lambda (b dtrain) (prediction b dtrain #:range '(0 . 2)))
                  "a part for training"
                  (lambda (b dtrain)
                    (booster-predict b dtrain #:training? #t #:iteration-range '(0 . 2)))
                  "a reset" (lambda (b _dtrain) (booster-reset! b))
                  "a round on another DMatrix"
                  (lambda (b _dtrain) (booster-update-one-iter! b 4 (car others)))
                  "a given round on another DMatrix"
                  (lambda (b _dtrain) (step-with-gradients! b 4 (car others) params))
                  "the margin" (lambda (_b dtrain)
                                 (dmatrix-set-float-info! dtrain "base_margin" (margin 1)))
                  "an OS thread"
                  (lambda (b dtrain)
                    (thread-wait (thread (lambda () (prediction b dtrain)) #:pool 'own)))))])
      (check > (calls-after! use!) 1 what)))

  ;; XGBoost keeps the predictions for 64 DMatrices at most.
  (test-case "given gradients train after the predictions for many other DMatrices"
    (define params (append absolute-error (hash-ref kinds "dart")))
    (define-values (b dtrain) (train-kind params))
    (define twin (copy-of b))
    (define twin-train (matrix params))
    (prediction b dtrain)
    (for ([other (in-list others)])
      (prediction b other))
    (prediction twin twin-train)
    (step-with-gradients! b 4 dtrain params)
    (step-with-gradients! twin 4 twin-train params)
    (check-equal? (prediction b (matrix params)) (prediction twin (matrix params)))
    (predict-for-training b dtrain)
    (check-equal? (native-calls (lambda () (step-with-gradients! b 5 dtrain params))) 1))

  ;; It drops all but 31 when a use finds 64, so of 70 it has the last 37.  Which ones
  ;; it has after one call for many DMatrices, or after an error, is not certain.
  (test-case "given gradients train on each of many DMatrices"
    (define many
      (for/list ([_ (in-range 70)])
        (matrix '())))
    (define-values (trained _dtrain) (train-kind absolute-error))
    (define twin (copy-of trained))
    (define twin-train (matrix '()))
    (prediction twin twin-train)
    (step-with-gradients! twin 4 twin-train '())
    (define expected (prediction twin (matrix '())))
    (define (predict-each b)
      (for ([dm (in-list many)])
        (prediction b dm)))
    (define (evaluate-at-once b)
      (booster-eval-one-iter b 0 (for/list ([dm (in-list many)]) (cons "data" dm))))
    (define (refuse-one b)
      (check-exn exn:fail? (lambda () (prediction b (last many) #:range '(0 . 99)))))
    (for ([use! (in-list (list predict-each
                               evaluate-at-once
                               (lambda (b) (refuse-one b) (predict-each b))))]
          [kept (in-list '(37 #f #f))])
      (define calls
        (for/list ([dm (in-list many)])
          (define b (copy-of trained))
          (use! b)
          (begin0 (native-calls (lambda () (step-with-gradients! b 4 dm '())))
                  (check-equal? (prediction b (matrix '())) expected))))
      (when kept
        (check-equal? (count (lambda (n) (= n (last calls))) calls) kept))))

  (test-case "given gradients of more outputs than the kept predictions have"
    (define two-quantiles "[0.2, 0.8]")
    (define params (cons '("booster" . "dart") quantile-error))
    (define gradients (margin 2))
    (define (train-two! b iter dtrain)
      (booster-train-one-iter! b iter dtrain gradients (make-f32vector 16 1.0)))
    (define-values (b dtrain) (train-kind params #:rounds 0))
    (predict-for-training b dtrain)
    (booster-set-param! b "quantile_alpha" two-quantiles)
    (train-two! b 0 dtrain)
    (define-values (twin twin-train)
      (train-kind (append params `(("quantile_alpha" . ,two-quantiles))) #:rounds 0))
    (train-two! twin 0 twin-train)
    (check-equal? (prediction b (matrix params)) (prediction twin (matrix params)))
    (define-values (trained trained-on) (train-kind params))
    (define copy (copy-of trained))
    (define copied-on (matrix params))
    (prediction copy copied-on)
    (predict-for-training trained trained-on)
    (for ([booster (in-list (list trained copy))])
      (booster-set-param! booster "quantile_alpha" two-quantiles))
    (prediction copy copied-on)
    (train-two! trained 4 trained-on)
    (train-two! copy 4 copied-on)
    (check-equal? (prediction trained (matrix params)) (prediction copy (matrix params))))

  ;; Without rounds XGBoost counts the outputs again in a prediction for training,
  ;; from the DMatrices that it knows by then.
  (test-case "given gradients after another DMatrix has changed the number of outputs"
    (define params '(("objective" . "reg:quantileerror") ("quantile_alpha" . "[0.2, 0.5, 0.8]")
                                                         ("num_feature" . "3")))
    (define gradients (margin 3))
    (define (train cache . uses)
      (define b (booster-create cache))
      (for ([param (in-list params)])
        (booster-set-param! b (car param) (cdr param)))
      (for ([dm (in-list uses)])
        (predict-for-training b dm))
      (booster-train-one-iter! b 0 (car uses) gradients (make-f32vector 24 1.0))
      (prediction b (matrix '())))
    (define dtrain (matrix '()))
    (check-equal? (train '() dtrain (matrix '())) (train (list dtrain) dtrain))))
