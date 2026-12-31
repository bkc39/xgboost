#lang racket/base

;; Predictions for a DMatrix that a model has scored, after its first score changed.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in racket/list make-list)
           (only-in racket/string string-replace)
           rackunit
           (only-in threading ~>)
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-predict
                               booster-serialize-to-bytes
                               booster-set-params!))
           "../main.rkt"
           (only-in "fixtures.rkt" prediction-as)
           (only-in "used-matrices.rkt" native-calls))

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))
  (define labels (for/list ([i (in-range 24)]) (/ (add1 (modulo (* 5 i) 7)) 10)))
  (define quiet '((verbosity . 0) (nthread . 1) (max_depth . 2)))

  (define (data)
    (dmatrix rows #:labels labels))

  (define kinds
    (hash "gbtree" '()
          "forest" '((num_parallel_tree . 3) (subsample . 0.5))
          "dart" '((booster . "dart") (rate_drop . 0.5) (one_drop . 1))
          "gblinear" '((booster . "gblinear") (updater . "coord_descent"))
          "multi-output trees" '((multi_strategy . "multi_output_tree"))))

  (define ((setting key value) b)
    (booster-set-param! b key value))

  (define (replace-base! b)
    (define config (booster-config b))
    (define base (cadr (regexp-match #rx"\"base_score\": *\"([^\"]*)\"" config)))
    (booster-set-config! b (string-replace config base "[3E0]")))

  (define changes
    (hash "base_score" (setting "base_score" 5)
          "a lower base_score" (setting 'base_score 1/4)
          "a logistic objective" (setting "objective" "reg:logistic")
          "a logarithm" (setting "objective" "count:poisson")
          "the same link" (setting "objective" "reg:absoluteerror")
          "both" (lambda (b)
                   (booster-set-param! b "base_score" 0.75)
                   (booster-set-param! b "objective" "reg:tweedie"))
          "both at once" (lambda (b)
                           (foreign:booster-set-params!
                            b
                            '(("objective" . "reg:gamma") ("base_score" . "2") ("eta" . "0.1"))))
          "with harmless ones after it" (lambda (b)
                                          (booster-set-param! b "base_score" 2)
                                          (booster-set-param! b "eta" 0.1)
                                          (booster-set-param! b "max_delta_step" 1))
          "a configuration" replace-base!
          "a rate" (setting "eta" 0.1)))

  (define (margins b dm)
    (predict b dm #:output 'margin))

  (define (score b dm)
    (booster-eval-one-iter b 0 (list (cons "same" dm))))

  (define (copy-of b)
    (bytes->booster (booster->bytes b)))

  (test-case "a scored DMatrix predicts, scores and trains as a new one after each change"
    (for* ([(kind params) (in-hash kinds)]
           [(name change!) (in-hash changes)])
      (with-check-info (['kind kind] ['change name])
        (define dtrain (data))
        (define valid (data))
        (define predicted (data))
        (define b
          (train dtrain #:rounds 3 #:params (append params quiet)
                 #:evals (list (cons "valid" valid)) #:verbose-eval #f))
        (margins b predicted)
        (change! b)
        (define new (copy-of b))
        (for ([dm (in-list (list dtrain valid predicted))])
          (check-equal? (margins b dm) (margins new (data)))
          (check-equal? (predict b dm) (predict new (data)))
          (check-equal? (score b dm) (score new (data))))
        (check-equal? (predict b dtrain) (predict b rows))
        ;; A dart round draws the trees that it drops, and XGBoost saves no rate for gblinear.
        (unless (member kind '("dart" "gblinear"))
          (booster-update-one-iter! b 3 dtrain)
          (booster-update-one-iter! new 3 (data))
          (check-equal? (predict b dtrain) (predict new (data)))))))

  (test-case "the first use after a change may be a score, a round, or one with given gradients"
    (define ones (make-list 24 1))
    (define uses
      (list (lambda (b dm) (score b dm))
            (lambda (b dm) (booster-update-one-iter! b 3 dm))
            (lambda (b dm) (booster-train-one-iter! b 3 dm labels ones))))
    (for* ([use! (in-list uses)]
           [change! (in-hash-values changes)])
      (define dm (data))
      (define b (train dm #:rounds 3 #:params quiet))
      (change! b)
      (define new (copy-of b))
      (check-equal? (use! b dm) (use! new (data)))
      (check-equal? (margins b dm) (margins new (data)))))

  (test-case "a base margin takes the place of the first score before and after a change"
    (define dm (data))
    (define b (train dm #:rounds 3 #:params quiet))
    (define offsets (for/list ([i (in-range 24)]) (/ i 8)))
    (dmatrix-set-base-margin! dm offsets)
    (booster-set-param! b "base_score" 5)
    (define fresh (dmatrix rows #:labels labels #:base-margin offsets))
    (check-equal? (margins b dm) (margins (copy-of b) fresh)))

  (test-case "a change without a round, and before the first"
    (define dm (data))
    (define b (train dm #:rounds 0 #:params quiet))
    (margins b dm)
    (booster-set-param! b "base_score" 5)
    (check-equal? (margins b dm) (make-list 24 5.0))
    (define early (booster))
    (booster-set-params! early quiet)
    (define (first-margins used)
      (prediction-as f32vector->list
                     (foreign:booster-predict early used #:training? #t #:output 'margin)))
    (define estimated (first-margins dm))
    (booster-set-param! early "base_score" 3)
    (check-equal? (first-margins dm) (first-margins (data)))
    (check-not-equal? (first-margins dm) estimated)
    (booster-update-one-iter! early 0 dm)
    (check-equal? (predict early dm)
                  (~> (train (data) #:rounds 1 #:params (cons '(base_score . 3) quiet))
                      (predict rows))))

  (test-case "a change that is refused, and one that changes nothing, keep the predictions"
    (define dm (data))
    (define b (train dm #:rounds 3 #:params quiet))
    (define before (margins b dm))
    (define calls (native-calls (lambda () (margins b dm))))
    (define base (cadr (regexp-match #rx"\"base_score\": *\"\\[([^]]*)" (booster-config b))))
    (for ([change! (in-list (list void
                                  (setting "base_score" base)
                                  (setting "num_parallel_tree" 2)
                                  (lambda (model)
                                    (check-exn #rx"another number of outputs"
                                               (lambda ()
                                                 (booster-set-param! model "num_class" 3))))))])
      (change! b)
      (check-equal? (native-calls (lambda () (check-equal? (margins b dm) before))) calls)))

  (define (calls-to-set b key value)
    (native-calls (lambda () (booster-set-param! b key value))))

  (test-case "a parameter that changes no tree or output is set without a copy"
    (define b (train (data) #:rounds 3 #:params quiet))
    (define quick (calls-to-set b "eta" 0.1))
    (check < quick (calls-to-set b "base_score" 1))
    (for ([(key values)
           (in-hash (hash "max_delta_step" '(0 1 0.5 1e6)
                          "scale_pos_weight" '(0 1 3 0.25)
                          "eval_metric" '("mae" rmse "ndcg@3-" "map" "pre@10" "error@0.25"
                                                "tweedie-nloglik@1.5" "normal-nloglik")))]
          #:when #t
          [value (in-list values)])
      (check-equal? (calls-to-set b key value) quick (format "~a ~a" key value))))

  (test-case "what XGBoost may refuse is tried on a copy, and leaves the model"
    (for ([metric (in-list '("nothing" "ams" "quantile" "error@" "tweedie-nloglik@3"))])
      (define b (train (data) #:rounds 2 #:params quiet))
      (define before (foreign:booster-serialize-to-bytes b))
      (define refused?
        (with-handlers ([exn:fail? (lambda (_e) #t)])
          (booster-set-param! b "eval_metric" metric)
          #f))
      (when refused?
        (check-equal? (foreign:booster-serialize-to-bytes b) before metric)))
    (define sides (dmatrix rows #:labels (for/list ([i (in-range 24)]) (modulo i 2))))
    (define b (train sides #:rounds 2 #:objective "binary:logistic" #:params quiet))
    (for ([key (in-list '("max_delta_step" "scale_pos_weight"))])
      (check-exn #rx"FFI call failed" (lambda () (booster-set-param! b key -1)))))

  (test-case "a parameter that is set quickly has its effect"
    (define sides (for/list ([i (in-range 24)]) (modulo (quotient i 5) 2)))
    (define (fit . params)
      (train (dmatrix rows #:labels sides) #:rounds 2 #:objective "binary:logistic"
             #:params (append params quiet)))
    (for ([param (in-list '((max_delta_step . 0.05) (scale_pos_weight . 4)))])
      (define dm (dmatrix rows #:labels sides))
      (define later
        (train dm #:rounds 0 #:objective "binary:logistic" #:params (cons '(base_score . 0.5) quiet)))
      (booster-set-param! later (car param) (cdr param))
      (booster-update-one-iter! later 0 dm)
      (booster-update-one-iter! later 1 dm)
      (check-equal? (predict later rows) (predict (fit '(base_score . 0.5) param) rows))
      (check-not-equal? (predict later rows) (predict (fit '(base_score . 0.5)) rows)))
    (define b (fit '(eval_metric . "error")))
    (score b (data))
    (booster-set-param! b "eval_metric" "mae")
    (check-regexp-match #rx"same-error.*same-mae" (score b (data)))))
