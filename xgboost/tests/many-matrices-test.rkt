#lang racket/base

;; XGBoost keeps the predictions of a booster for 64 DMatrices at most, and drops
;; many at once.  A round with given gradients needs them, so it must know.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/list first last rest)
           rackunit
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
           "used-matrices.rkt")

  (define (predict-new b n #:output [output 'value])
    (for/list ([_ (in-range n)])
      (define dm (matrix '()))
      (prediction b dm #:output output)
      dm))

  (define (predict-for-training b dm #:output [output 'margin])
    (define-values (_predictions _shape)
      (booster-predict b dm #:output output #:training? #t))
    (void))

  ;; Against a round on a copy of the booster, on a DMatrix that it has just predicted.
  (define-check (check-round b dtrain n-outputs in-windows)
    (define iter (booster-boosted-rounds b))
    (define twin (copy-of b))
    (define fresh (matrix '()))
    (prediction twin fresh)
    (define gradients (margin n-outputs #:seed iter))
    (define ones (make-f32vector (* 8 n-outputs) 1.0))
    (parameterize ([current-pointer-window-hook in-windows])
      (booster-train-one-iter! b iter dtrain gradients ones))
    (booster-train-one-iter! twin iter fresh gradients ones)
    (check-equal? (prediction (copy-of b) (matrix '())) (prediction twin (matrix '()))))

  (test-case "a round after a prediction that took a second native call"
    (define three-quantiles
      '(("objective" . "reg:quantileerror") ("quantile_alpha" . "[0.2, 0.5, 0.8]")
                                            ("base_score" . "0.5")))
    (for ([in-use (in-range 58 67)])
      (define-values (b dtrain) (train-kind three-quantiles #:rounds 2))
      (define others (predict-new b in-use))
      (for ([_ (in-range 3)])
        (booster-set-param! b "gamma" "0.0")
        (predict-for-training b dtrain)
        (for-each dmatrix-free! (predict-new b 1))
        (with-check-info (['in-use in-use])
          (check-round b dtrain 3 void)))
      (check-true (andmap dmatrix? others))))

  (define (trained)
    (define-values (b _dtrain) (train-kind absolute-error #:rounds 2))
    (copy-of b))

  (test-case "a round after a refused prediction with as many DMatrices as XGBoost keeps"
    (define b (trained))
    (define dtrain (matrix '()))
    (define before (predict-new b 33))
    (predict-for-training b dtrain)
    (define after (predict-new b 30))
    (check-exn exn:fail? (lambda () (prediction b (last after) #:range '(0 . 99))))
    (dmatrix-free! (first before))
    (define more (predict-new b 2))
    (check-round b dtrain 1 void)
    (check-true (andmap dmatrix? (append (rest before) after more))))

  (test-case "a round after a DMatrix was collected during a prediction"
    (define b (trained))
    (define dtrain (matrix '()))
    (define collected (box (predict-new b 1 #:output 'margin)))
    (define others (predict-new b 32 #:output 'margin))
    (predict-for-training b dtrain)
    (define after (predict-new b 30 #:output 'margin))
    (define used (matrix '()))
    (define (collect)
      (when (unbox collected)
        (set-box! collected #f)
        (for ([_ (in-range 2)])
          (collect-garbage)
          (sleep 0.05))))
    (parameterize ([current-pointer-window-hook collect])
      (predict-for-training b used #:output 'value))
    (define more (predict-new b 1))
    (check-round b dtrain 1 void)
    (check-true (andmap dmatrix? (append others after (list used) more))))

  ;; Another thread may run in each window.
  (test-case "a round while other DMatrices are predicted"
    (for* ([in-use (in-range 60 66)]
           [complete? (in-list '(#t #f))])
      (define b (trained))
      (define dtrain (matrix '()))
      (prediction b dtrain)
      (define others (predict-new b in-use))
      (unless complete?
        (prediction b dtrain #:range '(0 . 1)))
      (define more '())
      (define (predict-more)
        (parameterize ([current-pointer-window-hook void])
          (set! more (append (predict-new b 1) more))))
      (with-check-info (['in-use in-use] ['complete? complete?])
        (check-round b dtrain 1 predict-more))
      (check-true (andmap dmatrix? (append others more)))))

  ;; The memory for the list of them would show here.
  (test-case "a use costs the same with any number of DMatrices, after an error too"
    (define b (trained))
    (define used (matrix '()))
    (check-exn exn:fail? (lambda () (prediction b used #:range '(0 . 99))))
    (define (bytes-for-use)
      (define before (current-memory-use 'cumulative))
      (prediction b used)
      (- (current-memory-use 'cumulative) before))
    (define (least-for-use)
      (for/fold ([least +inf.0]) ([_ (in-range 100)])
        (min least (bytes-for-use))))
    (define some (predict-new b 100))
    (define for-some (least-for-use))
    (define many (predict-new b 4000))
    (check < (least-for-use) (* 2 for-some))
    (check-true (andmap dmatrix? (append some many))))

  (test-case "two OS threads follow a margin once each"
    (define-values (b _dtrain) (train-kind '()))
    (define dm (matrix '() (margin 1)))
    (define go (make-semaphore 0))
    (define results (make-channel))
    (define (calls-to-predict)
      (define predicted #f)
      (define calls (native-calls (lambda () (set! predicted (prediction b dm)))))
      (cons calls predicted))
    (define other
      (thread (lambda ()
                (for ([_ (in-range 5)])
                  (semaphore-wait go)
                  (channel-put results (calls-to-predict))))
              #:pool 'own))
    (define (check-both calls)
      (define expected
        (cons calls (prediction b (matrix '() (dmatrix-get-float-info dm "base_margin")))))
      (check-equal? (calls-to-predict) expected)
      (semaphore-post go)
      (check-equal? (channel-get results) expected))
    (for-each check-both '(1 1))
    (dmatrix-set-float-info! dm "base_margin" (margin 1 #:seed 2))
    (for-each check-both '(2 1 1))
    (thread-wait other))

  (test-case "predictions count again once fewer DMatrices are in use"
    (define-values (b dtrain) (train-kind absolute-error))
    (define (calls-for-round)
      (predict-for-training b dtrain)
      (define iter (booster-boosted-rounds b))
      (define calls (native-calls (lambda () (step-with-gradients! b iter dtrain '()))))
      (check-equal? (prediction b dtrain) (prediction (copy-of b) (matrix '())))
      calls)
    (check-equal? (calls-for-round) 1)
    (define others (predict-new b 70))
    (check > (calls-for-round) 1)
    (for-each dmatrix-free! others)
    (check-equal? (calls-for-round) 1)))
