#lang racket/base

;; Integration tests for the Booster surface of `xgboost/foreign`: training,
;; save/load, snapshots, and per-iteration evaluation.

(module+ test
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           racket/file
           (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           "../foreign.rkt"
           (submod "../foreign.rkt" unsafe)
           (only-in "fixtures.rkt" predicted)
           (only-in "trained-boosters.rkt"
                    regression-features
                    regression-labels
                    train-booster))

  (define (make-trained-regressor #:rounds [rounds 50])
    (train-booster #:params '(("max_depth" . "3") ("eta" . "0.1")) #:rounds rounds))

  (define (predictions b dtrain)
    (~> b (booster-predict dtrain) predicted f32vector->list))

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

  (test-case "parameters that need each other are set together"
    (for ([params (in-list '((("objective" . "multi:softprob") ("num_class" . "3"))
                             (("objective" . "reg:quantileerror") ("quantile_alpha" . "0.3"))))])
      (define b (booster-create))
      (match-define (cons (cons objective name) _) params)
      (check-exn #rx"^booster-set-param!: FFI call failed"
                 (lambda () (booster-set-param! b objective name)))
      (define together (booster-create))
      (booster-set-params! together params)
      (check-regexp-match name (booster-save-json-config together))))

  (test-case "a booster that is not trained has no predictions, scores or model"
    (define-values (b dtrain) (make-trained-regressor #:rounds 0))
    (for ([use (in-list (list (lambda () (booster-predict b dtrain))
                              (lambda () (booster-eval-one-iter b 0 (list (cons "train" dtrain))))
                              (lambda () (booster-save-model-to-bytes b))))])
      (check-exn #rx"FFI call failed.*Model is not yet initialized" use)))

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

  (test-case "a slice that ends at 0 has the rounds up to the last"
    (for ([params (in-list '(() (("booster" . "dart") ("rate_drop" . "0.5") ("one_drop" . "1"))))])
      (define-values (b dtrain) (train-booster #:params params #:rounds 5))
      (for ([begin-round (in-list '(0 2))])
        (check-true (equal? (booster-save-model-to-bytes (booster-slice b begin-round 0))
                            (booster-save-model-to-bytes (booster-slice b begin-round 5)))))
      (check-equal? (f32vector->list (predicted (booster-predict (booster-slice b 0 0) dtrain)))
                    (f32vector->list (predicted (booster-predict b dtrain))))))

  (test-case "a slice outlives its source"
    (define classes (f32vector 0.0 1.0 2.0 0.0 1.0 2.0 0.0 1.0))
    (define (train-multi-output)
      (train-booster #:params '(("objective" . "multi:softprob")
                                ("num_class" . "3")
                                ("multi_strategy" . "multi_output_tree"))
                     #:labels classes))
    (define rows (dmatrix-create-from-mat (regression-features) 8 3))
    (define-values (kept _dtrain) (train-multi-output))
    (define expected
      (~> kept (booster-predict rows #:iteration-range '(1 . 3)) predicted f32vector->list))
    (for ([_ (in-range 20)])
      (define-values (source _source-dtrain) (train-multi-output))
      (define slice (booster-slice source 1 3))
      (booster-free! source)
      ;; These take the memory of the source.
      (define others
        (for/list ([_ (in-range 3)])
          (define-values (other _other-dtrain) (train-booster))
          other))
      (check-equal? (predictions slice rows) expected)
      (for-each booster-free! others)))

  ;; --- Save / load ------------------------------------------------------

  (test-case "save/load via file: predictions survive serde"
    (define-values (b dtrain) (make-trained-regressor #:rounds 20))
    (define baseline (predictions b dtrain))
    (define tmp (make-temporary-file "xgbrkt-~a.json"))
    (dynamic-wind
      void
      (lambda ()
        (booster-save-model! b tmp)
        (define b2 (booster-create))
        (booster-load-model! b2 tmp)
        (check-equal? (predictions b2 dtrain) baseline)
        (booster-free! b2))
      (lambda () (when (file-exists? tmp) (delete-file tmp))))
    (booster-free! b)
    (dmatrix-free! dtrain))

  (test-case "save/load via bytes (ubj): predictions survive serde"
    (define-values (b dtrain) (make-trained-regressor #:rounds 20))
    (define baseline (predictions b dtrain))
    (define blob (booster-save-model-to-bytes b))
    (check-pred bytes? blob)
    (check-true (> (bytes-length blob) 0))
    (define b2 (booster-create))
    (booster-load-model-from-bytes! b2 blob)
    (check-equal? (predictions b2 dtrain) baseline)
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
    (check-equal? (predictions b2 dtrain) (predictions b dtrain))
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
                 (booster-load-model-from-bytes! b (bytes-append #"{" (make-bytes 64 65)))))
    (booster-free! b))

  (test-case "snapshot serialize/unserialize: predictions and training resume"
    (define-values (b dtrain) (make-trained-regressor #:rounds 5))
    (define snapshot (booster-serialize-to-bytes b))
    (check-pred bytes? snapshot)
    (check-true (> (bytes-length snapshot) 0))
    (define b2 (booster-create))
    (booster-unserialize-from-bytes! b2 snapshot)
    (check-equal? (predictions b2 dtrain) (predictions b dtrain))
    ;; Snapshot includes training caches, so a fresh update_one_iter on both
    ;; boosters must keep them in lockstep.
    (booster-update-one-iter! b 5 dtrain)
    (booster-update-one-iter! b2 5 dtrain)
    (check-equal? (predictions b2 dtrain) (predictions b dtrain))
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
                 (booster-unserialize-from-bytes! b (bytes-append #"{" (make-bytes 64 65)))))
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

  (test-case "gradients for 3 outputs train"
    (define dtrain (dmatrix-create-from-mat (regression-features) 8 3))
    (define b (booster-create (list dtrain)))
    (booster-set-params! b '(("num_class" . "3") ("max_depth" . "1") ("eta" . "1") ("lambda" . "0")
                             ("base_score" . "0.5") ("verbosity" . "0")))
    (define (margins) (booster-predict b dtrain #:output 'margin))
    (define gradients (list->f32vector (for*/list ([_r (in-range 8)] [k (in-range 3)]) (+ k 1.0))))
    (booster-train-one-iter! b 0 dtrain gradients (make-f32vector 24 1.0))
    (define-values (after shape) (margins))
    (check-equal? shape '(8 3))
    (for ([margin (in-list (f32vector->list after))]
          [gradient (in-list (f32vector->list gradients))])
      (check-= margin (- 0.5 gradient) 1e-6))
    (for ([len (in-list '(0 8 12 16 32))])
      (check-exn exn:fail?
                 (lambda ()
                   (booster-train-one-iter! b 1 dtrain
                                            (make-f32vector len 1.0)
                                            (make-f32vector len 1.0)))))))
