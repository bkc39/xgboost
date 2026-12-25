#lang racket/base

;; To read a result of any size takes a native call for the size and one for the
;; contents, and another thread may change the result in between.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           rackunit
           "../foreign.rkt"
           (only-in "../foreign/error.rkt" xgb-check)
           (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
           "used-matrices.rkt")

  ;; `change!` runs once, in the window after the first `skipped` ones.  Returns the
  ;; results of `read`, and whether there was such a window.
  (define (read-while read change! #:after [skipped 0])
    (define windows 0)
    (define (in-window)
      (define now? (= windows skipped))
      (set! windows (add1 windows))
      (when now?
        (parameterize ([current-pointer-window-hook void])
          (change!))))
    (define results
      (parameterize ([current-pointer-window-hook in-window])
        (call-with-values read list)))
    (values results (> windows skipped)))

  (define-check (check-changed read change!)
    (define before (call-with-values read list))
    (define-values (results _changed?) (read-while read change!))
    (check-not-equal? results before)
    (check-equal? results (call-with-values read list)))

  (define (trained [params '()] #:rounds [rounds 1])
    (train-kind params #:rounds rounds))

  (test-case "an attribute that changes while it is read"
    (define-values (b _dtrain) (trained))
    (define (read)
      (booster-get-attr b "note"))
    (booster-set-attr! b "note" "some")
    (for ([value (in-list '("a longer one" "short" ""))])
      (check-changed read (lambda () (booster-set-attr! b "note" value)))
      (booster-set-attr! b "note" "some"))
    (check-changed read (lambda () (booster-delete-attr! b "note"))))

  (test-case "names that change while they are read"
    (define-values (b dtrain) (trained))
    (booster-set-attr! b "first" "1")
    (check-changed (lambda () (booster-get-attr-names b))
                   (lambda () (booster-set-attr! b "second" "2")))
    (check-changed (lambda () (booster-get-attr-names b))
                   (lambda () (booster-delete-attr! b "first")))
    (for ([(read write!)
           (in-hash (hash (lambda () (booster-get-feature-info b "feature_name"))
                          (lambda (names) (booster-set-feature-info! b "feature_name" names))
                          (lambda () (dmatrix-get-feature-info dtrain "feature_name"))
                          (lambda (names)
                            (dmatrix-set-feature-info! dtrain "feature_name" names))))])
      (write! '("a" "b" "c"))
      (check-changed read (lambda () (write! '("one" "two" "three"))))
      (check-changed read (lambda () (write! '("x" "y" "z"))))))

  (test-case "a booster that trains while it is read"
    (define names '("a" "b" "c"))
    (define types '("q" "q" "q"))
    (for ([read (in-list (list booster-dump-model
                               (lambda (b) (booster-dump-model-with-features b names types))
                               booster-save-model-to-bytes
                               booster-serialize-to-bytes
                               (lambda (b)
                                 (define score (booster-feature-score b))
                                 (list (hash-ref score 'features)
                                       (hash-ref score 'shape)
                                       (f32vector->list (hash-ref score 'scores))))))])
      (define-values (b dtrain) (trained '(("colsample_bytree" . "0.4") ("seed" . "1"))))
      (define (train-more)
        (for ([iter (in-range 1 9)])
          (booster-update-one-iter! b iter dtrain)))
      (check-changed (lambda () (read b)) train-more))
    (define-values (b dtrain) (trained #:rounds 2))
    (check-changed (lambda () (prediction b dtrain #:output 'leaf))
                   (lambda () (booster-update-one-iter! b 2 dtrain))))

  (test-case "a model that is replaced by a smaller one while it is read"
    (define-values (small dtrain) (trained))
    (define model (booster-save-model-to-bytes small))
    (for ([read (in-list (list booster-dump-model
                               booster-save-model-to-bytes
                               (lambda (b) (prediction b dtrain #:output 'leaf))))])
      (define-values (b _dtrain) (trained #:rounds 6))
      (check-changed (lambda () (read b)) (lambda () (booster-load-model-from-bytes! b model)))))

  (test-case "parameters that change while a result is read"
    (define-values (b _dtrain) (trained))
    (check-changed (lambda () (booster-save-json-config b))
                   (lambda () (booster-set-param! b "max_depth" "11"))))

  ;; After a long line a booster reads the next one in one call.
  (test-case "metrics that change while the first long line of a booster is read"
    (define-values (b dtrain) (trained))
    (define-values (twin _twin-train) (trained))
    (define (read booster)
      (booster-eval-one-iter booster 0 (list (cons (make-string 600 #\a) dtrain))))
    (define (change-metric! booster)
      (booster-set-param! booster "eval_metric" "mae"))
    (define before (read twin))
    (change-metric! twin)
    (define-values (results _changed?)
      (read-while (lambda () (read b)) (lambda () (change-metric! b))))
    (check-not-equal? results (list before))
    (check-equal? results (list (read twin))))

  (test-case "the global configuration changes while it is read"
    (define before (xgboost-get-global-config))
    (check-changed xgboost-get-global-config
                   (lambda () (xgboost-set-global-config! "{\"nthread\": 12}")))
    (xgboost-set-global-config! before))

  (test-case "quantile cuts that change while they are read"
    (define (train-with-bins dm bins)
      (define b (booster-create (list dm)))
      (booster-set-param! b "tree_method" "hist")
      (booster-set-param! b "max_bin" bins)
      (booster-update-one-iter! b 0 dm))
    (define (cuts dm)
      (define-values (indptr values) (dmatrix-get-quantile-cut dm))
      (list (u64vector->list indptr) (f32vector->list values)))
    (for ([bins (in-list '("2" "8"))]
          [other-bins (in-list '("8" "2"))])
      (define dm (matrix '()))
      (train-with-bins dm bins)
      (check-changed (lambda () (cuts dm)) (lambda () (train-with-bins dm other-bins)))))

  ;; The first evaluation adds to the config, which tells the number of outputs.
  (test-case "another thread evaluates during a prediction for training or a round"
    (define (predict-for-training b dtrain)
      (define-values (predictions _shape) (booster-predict b dtrain #:training? #t))
      (f32vector->list predictions))
    (define (train b dtrain)
      (prediction b dtrain)
      (step-with-gradients! b 1 dtrain '())
      (prediction b dtrain))
    (for ([use (in-list (list predict-for-training train))])
      (define-values (twin twin-train) (trained))
      (define expected (use twin twin-train))
      (let loop ([skipped 0])
        (define-values (b dtrain) (trained))
        (define-values (results in-window?)
          (read-while (lambda () (use b dtrain))
                      (lambda () (evaluation b (matrix '())))
                      #:after skipped))
        (check-equal? results (list expected))
        (when in-window?
          (loop (add1 skipped))))))

  (test-case "a result that is too large has no message of an earlier call"
    (define-values (b dtrain) (trained))
    (check-exn exn:fail? (lambda () (prediction b dtrain #:range '(0 . 99))))
    (define (too-large)
      (xgb-check 'read (values 2 10)))
    (check-exn (lambda (e)
                 (string=? (exn-message e) "read: the result does not fit its buffer"))
               too-large)))
