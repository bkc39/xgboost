#lang racket/base

;; Integration tests for the Booster surface of `xgboost/foreign`: training,
;; prediction modes, save/load, snapshots, and per-iteration evaluation.

(module+ test
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           racket/file
           rackunit
           syntax/parse/define
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "fixtures.rkt" predicted))

  ;; Same fixture as the gtest regression test: 8x3, label ≈ 2*x0 + x1 - x2.
  (define (regression-features)
    (f32vector 1.0 2.0 0.5 2.0 1.0 1.5 3.0 0.5 0.0
               0.5 3.0 2.0 4.0 2.0 1.0 1.5 1.5 0.5
               2.5 3.5 1.5 0.0 1.0 0.0))
  (define (regression-labels)
    (f32vector 3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0))

  (define (make-trained-regressor #:rounds [rounds 50])
    (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
    (dmatrix-set-float-info! dtrain "label" (regression-labels))
    (define b (booster-create (list dtrain)))
    (booster-set-param! b "objective" "reg:squarederror")
    (booster-set-param! b "max_depth" "3")
    (booster-set-param! b "eta" "0.1")
    (booster-set-param! b "verbosity" "0")
    (for ([iter (in-range rounds)])
      (booster-update-one-iter! b iter dtrain))
    (values b dtrain))

  (test-case "booster create/free round-trip"
    (define b (booster-create))
    (check-pred booster? b)
    (booster-free! b))

  (test-case "second booster-free! raises a contract error (tag guard)"
    (define b (booster-create))
    (booster-free! b)
    ;; The tag flip makes the freed wrapper fail `booster?`, so a second
    ;; free is caught at the contract boundary instead of double-freeing.
    (check-exn exn:fail:contract?
               (lambda () (booster-free! b))))

  (test-case "booster-set-param! accepts known params"
    (define b (booster-create))
    (booster-set-param! b "objective" "reg:squarederror")
    (booster-set-param! b "max_depth" "3")
    (booster-free! b))

  (test-case "booster fits training data (MSE under threshold)"
    (define-values (b dtrain) (make-trained-regressor))
    (define preds (predicted (booster-predict b dtrain)))
    (check-equal? (f32vector-length preds) 8)
    (define labels (regression-labels))
    (define mse
      (/ (for/sum ([i (in-range 8)])
           (define d (- (f32vector-ref preds i) (f32vector-ref labels i)))
           (* d d))
         8))
    (check-true (< mse 3.0)
                (format "training MSE too high: ~a" mse))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "booster-predict copies; second call doesn't disturb the first"
    (define-values (b dtrain) (make-trained-regressor #:rounds 10))
    (define first (predicted (booster-predict b dtrain)))
    (define snapshot (f32vector->list first))
    (predicted (booster-predict b dtrain))              ; second call, result discarded
    (check-equal? (f32vector->list first) snapshot)
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "booster finalizer path: GC reclaims without explicit free"
    (for ([_ (in-range 64)])
      (booster-create))
    (collect-garbage) (collect-garbage) (collect-garbage)
    (check-true #t))

  ;; --- Save / load ------------------------------------------------------

  (test-case "save/load via file: predictions survive serde"
    (define-values (b dtrain) (make-trained-regressor #:rounds 20))
    (define baseline (predicted (booster-predict b dtrain)))
    (define tmp (make-temporary-file "xgbrkt-~a.json"))
    (dynamic-wind
      void
      (lambda ()
        (booster-save-model! b tmp)
        (define b2 (booster-create))
        (booster-load-model! b2 tmp)
        (define preds (predicted (booster-predict b2 dtrain)))
        (check-equal? (f32vector->list preds) (f32vector->list baseline))
        (booster-free! b2))
      (lambda () (when (file-exists? tmp) (delete-file tmp))))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "save/load via bytes (ubj): predictions survive serde"
    (define-values (b dtrain) (make-trained-regressor #:rounds 20))
    (define baseline (predicted (booster-predict b dtrain)))
    (define blob (booster-save-model-to-bytes b))
    (check-pred bytes? blob)
    (check-true (> (bytes-length blob) 0))
    (define b2 (booster-create))
    (booster-load-model-from-bytes! b2 blob)
    (check-equal? (f32vector->list (predicted (booster-predict b2 dtrain)))
                  (f32vector->list baseline))
    (booster-free! b2)
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "save/load via bytes (json): produces a JSON-shaped blob"
    (define-values (b dtrain) (make-trained-regressor #:rounds 5))
    (define blob (booster-save-model-to-bytes b #:format "json"))
    ;; First non-whitespace byte of an XGBoost JSON model is '{'.
    (check-equal? (bytes-ref blob 0) (char->integer #\{))
    (define b2 (booster-create))
    (booster-load-model-from-bytes! b2 blob)
    (check-equal?
     (f32vector->list (predicted (booster-predict b2 dtrain)))
     (f32vector->list (predicted (booster-predict b dtrain))))
    (booster-free! b2)
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "load-from-bytes on garbage raises with C error context"
    (define b (booster-create))
    (check-exn (lambda (e)
                 (and (exn:fail? e)
                      (regexp-match? #rx"XGBoosterLoadModelFromBuffer"
                                     (exn-message e))))
               (lambda ()
                 (booster-load-model-from-bytes! b (make-bytes 64 65))))
    (booster-free! b))

  (test-case "snapshot serialize/unserialize: predictions and training resume"
    (define-values (b dtrain) (make-trained-regressor #:rounds 5))
    (define snapshot (booster-serialize-to-bytes b))
    (check-pred bytes? snapshot)
    (check-true (> (bytes-length snapshot) 0))
    (define b2 (booster-create))
    (booster-unserialize-from-bytes! b2 snapshot)
    (check-equal?
     (f32vector->list (predicted (booster-predict b2 dtrain)))
     (f32vector->list (predicted (booster-predict b dtrain))))
    ;; Snapshot includes training caches, so a fresh update_one_iter on both
    ;; boosters must keep them in lockstep.
    (booster-update-one-iter! b 5 dtrain)
    (booster-update-one-iter! b2 5 dtrain)
    (check-equal?
     (f32vector->list (predicted (booster-predict b2 dtrain)))
     (f32vector->list (predicted (booster-predict b dtrain))))
    (booster-free! b2)
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "unserialize-from-bytes! on garbage raises with C error context"
    (define b (booster-create))
    (check-exn (lambda (e)
                 (and (exn:fail? e)
                      (regexp-match? #rx"XGBoosterUnserializeFromBuffer"
                                     (exn-message e))))
               (lambda ()
                 (booster-unserialize-from-bytes! b (make-bytes 64 65))))
    (booster-free! b))

  ;; --- Eval one iter ----------------------------------------------------

  (test-case "parse-eval-line: typical XGBoost output"
    (define h (parse-eval-line "[3]\ttrain-rmse:1.2345\teval-rmse:2.3456"))
    (check-equal? (hash-count h) 2)
    (check-= (hash-ref h "train-rmse") 1.2345 1e-9)
    (check-= (hash-ref h "eval-rmse")  2.3456 1e-9))

  (test-case "parse-eval-line: header-only / malformed input"
    (check-equal? (hash-count (parse-eval-line "[0]")) 0)
    (check-equal? (hash-count (parse-eval-line "")) 0))

  (test-case "booster-eval-one-iter returns the iter and named metrics"
    (define-values (b dtrain) (make-trained-regressor #:rounds 5))
    (define line (booster-eval-one-iter b 4 (list (cons "train" dtrain))))
    (check-true (regexp-match? #rx"^\\[4\\]" line)
                (format "expected line to start with [4]: ~s" line))
    (define metrics (parse-eval-line line))
    (check-true (hash-has-key? metrics "train-rmse")
                (format "expected train-rmse in ~s" metrics))
    (check-true (real? (hash-ref metrics "train-rmse")))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "booster-eval-one-iter handles the resize-on-rc=2 path"
    ;; Force the rc=2 retry by jamming the eval-line through with many
    ;; eval matrices labeled with long names — that pushes the result
    ;; string past the 512-byte fast-path guess.
    (define-values (b dtrain) (make-trained-regressor #:rounds 1))
    (define long-name (make-string 30 #\x))   ; 30 chars per dataset
    (define eval-set
      (for/list ([i (in-range 32)])           ; 32 entries × ~50 chars > 512
        (cons (format "~a~a" long-name i) dtrain)))
    (define line (booster-eval-one-iter b 0 eval-set))
    (check-true (> (string-length line) 512))
    (define metrics (parse-eval-line line))
    (check-equal? (hash-count metrics) 32)
    (booster-free! b)
    (dmatrix-free! dtrain))

  ;; --- Predict-mode keywords --------------------------------------------

  (test-case "booster-predict #:output 'margin returns nrow values"
    (define-values (b dtrain) (make-trained-regressor #:rounds 5))
    (define values   (predicted (booster-predict b dtrain)))
    (define margins  (predicted (booster-predict b dtrain #:output 'margin)))
    (check-equal? (f32vector-length margins) (f32vector-length values))
    ;; reg:squarederror has identity link, so margin == value for this objective.
    (for ([i (in-range (f32vector-length values))])
      (check-= (f32vector-ref margins i) (f32vector-ref values i) 1e-5))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "booster-predict #:output 'leaf returns nrow * ntree indices"
    (define-values (b dtrain) (make-trained-regressor #:rounds 7))
    (define n (dmatrix-nrow dtrain))
    (define leaves (predicted (booster-predict b dtrain #:output 'leaf)))
    ;; Output shape is nrow * ntree (here ntree == rounds == 7).
    (check-equal? (f32vector-length leaves) (* n 7))
    ;; Leaf indices are nonneg integers stored as floats.
    (for ([i (in-range (f32vector-length leaves))])
      (define v (f32vector-ref leaves i))
      (check-true (>= v 0))
      (check-equal? v (round v)))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "booster-predict #:output 'contribs returns nrow * (ncol+1) SHAP"
    (define-values (b dtrain) (make-trained-regressor #:rounds 5))
    (define n (dmatrix-nrow dtrain))
    (define ncol (dmatrix-ncol dtrain))
    (define shap (predicted (booster-predict b dtrain #:output 'contribs)))
    (check-equal? (f32vector-length shap) (* n (+ ncol 1)))
    ;; SHAP additivity: sum across contribution columns ≈ raw margin.
    (define margins (predicted (booster-predict b dtrain #:output 'margin)))
    (for ([i (in-range n)])
      (define row-sum
        (for/sum ([c (in-range (+ ncol 1))])
          (f32vector-ref shap (+ (* i (+ ncol 1)) c))))
      (check-= row-sum (f32vector-ref margins i) 1e-3))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "booster-predict #:iteration-range limits trees used"
    (define-values (b dtrain) (make-trained-regressor #:rounds 20))
    (define (over range)
      (f32vector->list (predicted (booster-predict b dtrain #:iteration-range range))))
    (define all (f32vector->list (predicted (booster-predict b dtrain))))
    (check-equal? (over '(0 . 20)) all)
    (check-not-equal? (over '(0 . 1)) all)
    ;; The base score is in both parts.
    (for ([head (in-list (over '(0 . 8)))]
          [tail (in-list (over '(8 . 20)))]
          [none (in-list (over '(20 . 20)))]
          [whole (in-list all)])
      (check-= (+ head tail) (+ whole none) 1e-4))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (define csr-indptr (u64vector 0 3 6 9 12 15 18 21 24))
  (define csr-indices (list->u32vector (for*/list ([_r (in-range 8)] [c (in-range 3)]) c)))
  (define (columns)
    (define cells (regression-features))
    (for/list ([c (in-range 3)])
      (list->f32vector (for/list ([r (in-range 8)]) (f32vector-ref cells (+ (* 3 r) c))))))

  (define-syntax-parse-rule (as-lists prediction:expr) ;; noqa
    (let-values ([(predictions shape) prediction])
      (list (f32vector->list predictions) shape)))

  ;; Each takes a booster and the keywords that the in-place functions share.
  (define in-place
    (hash "dense"
          (make-keyword-procedure
           (lambda (kws args b)
             (keyword-apply booster-predict-from-dense kws args b
                            (list (regression-features) 8 3))))
          "CSR"
          (make-keyword-procedure
           (lambda (kws args b)
             (keyword-apply booster-predict-from-csr kws args b
                            (list csr-indptr csr-indices (regression-features) 3))))
          "columnar"
          (make-keyword-procedure
           (lambda (kws args b)
             (keyword-apply booster-predict-from-columnar kws args b (list (columns)))))))

  (define (make-classifier)
    (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
    (dmatrix-set-float-info! dtrain "label" (f32vector 0.0 1.0 2.0 0.0 1.0 2.0 0.0 1.0))
    (define b (booster-create (list dtrain)))
    (for ([param (in-list '(("objective" "multi:softprob") ("num_class" "3") ("verbosity" "0")
                            ("min_child_weight" "0")))])
      (apply booster-set-param! b param))
    (for ([iter (in-range 4)])
      (booster-update-one-iter! b iter dtrain))
    (values b dtrain))

  (test-case "a prediction comes with its shape"
    (define-values (one one-dtrain) (make-trained-regressor #:rounds 4))
    (define-values (three three-dtrain) (make-classifier))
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

  ;; The DMatrix with the margin is the oracle.
  (test-case "a base margin shifts an in-place prediction as it does a DMatrix"
    (for ([make (in-list (list make-trained-regressor make-classifier))]
          [outputs (in-list '(1 3))])
      (define-values (b dtrain) (make))
      (define margin
        (list->f32vector (for/list ([i (in-range (* 8 outputs))])
                           (/ (exact->inexact (modulo (* i i) 7)) 4.0))))
      (define shifted (dmatrix-create-from-mat (regression-features) 8 3))
      (dmatrix-set-float-info! shifted "base_margin" margin)
      (for* ([output (in-list '(value margin))]
             [(layout predict) (in-hash in-place)])
        (with-check-info (['layout layout] ['output output] ['outputs outputs])
          (define plain (as-lists (booster-predict b dtrain #:output output)))
          (define want (as-lists (booster-predict b shifted #:output output)))
          (check-not-equal? want plain)
          (check-equal? (as-lists (predict b #:output output #:base-margin margin)) want)
          (check-equal? (as-lists (predict b #:output output)) plain)))))

  (test-case "a base margin of the wrong length is refused"
    (define-values (b _dtrain) (make-trained-regressor #:rounds 2))
    (for* ([(layout predict) (in-hash in-place)]
           [len (in-list '(0 1 7 9))])
      (with-check-info (['layout layout])
        (check-exn (lambda (e)
                     (and (exn:fail:contract? e)
                          (regexp-match?
                           (format "base_margin has length ~a, but there are 8 rows" len)
                           (exn-message e))))
                   (lambda () (predict b #:base-margin (make-f32vector len 1.0))))))
    (for ([predict (in-hash-values in-place)])
      (check-exn #rx"Invalid shape of base_margin"
                 (lambda () (predict b #:base-margin (make-f32vector 16 1.0))))))

  (test-case "no iteration range reaches XGBoost's memory out of bounds"
    (define-values (b dtrain) (make-trained-regressor #:rounds 3))
    (define predictors
      (cons (make-keyword-procedure
             (lambda (kws args booster) (keyword-apply booster-predict kws args booster (list dtrain))))
            (hash-values in-place)))
    (define (config begin end)
      (format (string-append "{\"type\":0,\"training\":false,\"strict_shape\":false,"
                             "\"missing\":NaN,\"iteration_begin\" :\n~a,\"iteration_end\": ~a}")
              begin end))
    (define (refused-range? e)
      (and (exn:fail:contract? e)
           (regexp-match? #rx"^booster-predict.*iteration range is out of bounds" (exn-message e))))
    (for ([predict (in-list predictors)])
      ;; XGBoost keeps 32 bits: the first two are -1 and 1 to it.
      (for ([range (in-list `((0 . ,(sub1 (expt 2 32))) (0 . ,(add1 (expt 2 32)))
                              (0 . ,(expt 2 31)) (4 . 0) (4 . 3) (1000000000 . 0)
                              (,(sub1 (expt 2 32)) . 2)))])
        (check-exn refused-range? (lambda () (predict b #:iteration-range range))))
      (for ([range (in-list `((4 0) (-1 0) (0 -1) (-1 -1) (0 ,(sub1 (expt 2 32)))))])
        (check-exn refused-range? (lambda () (predict b #:config (apply config range)))))
      (check-equal? (as-lists (predict b #:config (config 1 3)))
                    (as-lists (predict b #:iteration-range '(1 . 3))))
      (check-exn #rx"FFI call failed" (lambda () (predict b #:iteration-range '(0 . 4))))))

  (test-case "#:training? keeps dart from dropping trees"
    (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
    (dmatrix-set-float-info! dtrain "label" (regression-labels))
    (define b (booster-create (list dtrain)))
    (for ([param (in-list '(("booster" "dart") ("rate_drop" "0.9") ("one_drop" "1") ("seed" "3")
                            ("verbosity" "0")))])
      (apply booster-set-param! b param))
    (for ([iter (in-range 6)])
      (booster-update-one-iter! b iter dtrain))
    (define (margins training?)
      (f32vector->list
       (predicted (booster-predict b dtrain #:output 'margin #:training? training?))))
    (check-equal? (margins #f) (margins #f))
    (check-not-equal? (margins #t) (margins #f)))

  (test-case "gradients for 3 outputs train"
    (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
    (define b (booster-create (list dtrain)))
    (for ([param (in-list '(("num_class" "3") ("max_depth" "1") ("eta" "1") ("lambda" "0")
                            ("verbosity" "0")))])
      (apply booster-set-param! b param))
    (define (margins) (booster-predict b dtrain #:output 'margin))
    (define-values (before _shape) (margins))
    (define gradients (list->f32vector (for*/list ([_r (in-range 8)] [k (in-range 3)]) (+ k 1.0))))
    (booster-train-one-iter! b 0 dtrain gradients (make-f32vector 24 1.0))
    (define-values (after shape) (margins))
    (check-equal? shape '(8 3))
    (for ([old (in-list (f32vector->list before))]
          [new (in-list (f32vector->list after))]
          [gradient (in-list (f32vector->list gradients))])
      (check-= new (- old gradient) 1e-6))
    (for ([len (in-list '(0 8 12 16 32))])
      (check-exn exn:fail?
                 (lambda ()
                   (booster-train-one-iter! b 1 dtrain
                                            (make-f32vector len 1.0)
                                            (make-f32vector len 1.0)))))))
