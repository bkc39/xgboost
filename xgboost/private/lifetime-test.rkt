#lang racket/base

(module+ test
  (require "test-runtime.rkt" ;; noqa
           ffi/vector
           racket/list
           rackunit
           (prefix-in ffi: "../foreign.rkt")
           (only-in "../foreign/array-interface.rkt" pinned-buffer-count)
           "../main.rkt"
           "../tests/input-kinds.rkt")

  (define (force-gc!)
    (for ([_ (in-range 3)])
      (collect-garbage)))

  (test-case "DMatrix slice survives parent GC"
    (define slice
      (let ()
        (define parent
          (ffi:dmatrix-create-from-dense
           (f32vector 1.0 2.0
                      3.0 4.0
                      5.0 6.0)
           3 2))
        (ffi:dmatrix-slice parent '(2 0))))
    (force-gc!)
    (check-equal? (ffi:dmatrix->list slice)
                  '((5.0 6.0) (1.0 2.0))))

  (test-case "Booster retains training DMatrix across GC"
    (define b
      (let ()
        (define dtrain
          (dmatrix '((1.0 2.0) (2.0 3.0) (3.0 4.0) (4.0 5.0))
                   #:labels '(1.0 2.0 3.0 4.0)))
        (train dtrain
               #:objective "reg:squarederror"
               #:verbosity 0
               #:rounds 5)))
    (force-gc!)
    (define cached-dm (first (booster-cache b)))
    (define line (booster-eval-one-iter b 4 (list (cons "train" cached-dm))))
    (check-true (hash-has-key? (parse-eval-line line) "train-rmse")))

  (test-case "Low-level booster-create retains cache DMatrices across GC"
    ;; ffi:booster-create receives a list of DMatrix cpointers and returns a
    ;; bare booster cpointer.  The wrapper must pin the cache list to the
    ;; booster's lifetime; without that, dropping the user-side DMatrix
    ;; reference would make the booster's update_one_iter touch freed memory.
    ;; Drop the local DMatrix reference inside the let; only the booster's
    ;; internal cache table holds it after the let returns.
    (define b
      (let ()
        (define dm
          (ffi:dmatrix-create-from-dense
           (f32vector 1.0 2.0
                      3.0 4.0
                      5.0 6.0
                      7.0 8.0)
           4 2))
        (ffi:dmatrix-set-float-info! dm "label" (f32vector 1.0 2.0 3.0 4.0))
        (define booster (ffi:booster-create (list dm)))
        (ffi:booster-set-param! booster "objective" "reg:squarederror")
        (ffi:booster-set-param! booster "verbosity" "0")
        (ffi:booster-update-one-iter! booster 0 dm)
        booster))
    (force-gc!)
    ;; Predict on a fresh DMatrix.  If the cache retention failed, the
    ;; booster's internal cache slot points at freed C-side memory, which
    ;; XGBoost may probe during inference.  Either way, the booster must
    ;; still produce predictions of the right shape.
    (define dm2
      (ffi:dmatrix-create-from-dense
       (f32vector 0.5 0.5
                  1.0 1.0)
       2 2))
    (define preds (ffi:booster-predict b dm2))
    (check-equal? (f32vector-length preds) 2))

  ;; L14
  (test-case "every kind of input gives back its buffers and DMatrices"
    (define rows '((1.0 2.0 +nan.0) (2.0 +nan.0 0.5) (3.0 1.0 2.0)))
    (define ys '(1.0 2.0 3.0))
    (define model (train rows #:labels ys #:rounds 1 #:verbosity 0))
    (define-values (indptr indices entries) (rows->csr rows))
    (define-values (column-indptr row-indices column-entries) (rows->csc rows))
    (define columns (rows->columns rows))
    (define make-matrix
      (list* (lambda () (csr->dmatrix indptr indices entries 3 #:labels ys))
             (lambda () (csc->dmatrix column-indptr row-indices column-entries 3 #:labels ys))
             (lambda () (columns->dmatrix columns #:labels ys))
             (for/list ([k (in-list data-kinds)])
               (define-values (X ncol) (kind-input k rows))
               (lambda () (dmatrix X #:ncol ncol #:labels ys #:weights ys)))))
    (define predict-in-place
      (list* (lambda () (inplace-predict-csr model indptr indices entries 3))
             (lambda () (inplace-predict-columns model columns))
             (for/list ([k (in-list data-kinds)])
               (define-values (X ncol) (kind-input k rows))
               (define named (train X #:ncol ncol #:labels ys #:rounds 1 #:verbosity 0))
               (lambda () (inplace-predict named X #:ncol ncol)))))
    (force-gc!)
    (define baseline (pinned-buffer-count))
    (define matrices
      (for*/list ([_ (in-range 20)] [make (in-list make-matrix)])
        (make-weak-box (make))))
    (for* ([_ (in-range 20)] [predict (in-list predict-in-place)])
      (predict))
    (force-gc!)
    (check-equal? (pinned-buffer-count) baseline)
    (check-equal? (count weak-box-value matrices) 0))

  (test-case "Repeated train/predict cycles do not leak Racket-heap memory"
    ;; current-memory-use measures Racket-managed memory only; XGBoost's
    ;; native allocations live off-heap and won't show here.  This test
    ;; catches catastrophic wrapper-struct accumulation, not C-side leaks.
    (define (one-cycle)
      (define dm
        (dmatrix '((1.0 2.0 0.5)
                   (2.0 1.0 1.5)
                   (3.0 0.5 0.0)
                   (0.5 3.0 2.0))
                 #:labels '(3.5 3.5 6.5 2.0)))
      (define b (train dm
                       #:objective "reg:squarederror"
                       #:max-depth 2
                       #:eta 0.2
                       #:verbosity 0
                       #:rounds 5))
      (predict b dm))
    (one-cycle)
    (force-gc!)
    (define baseline (current-memory-use))
    ;; 100 train/predict cycles still surfaces catastrophic wrapper-struct
    ;; accumulation while fitting the package-build service's per-test budget.
    (for ([_ (in-range 100)])
      (one-cycle))
    (force-gc!)
    (define growth (- (current-memory-use) baseline))
    (check-true (< growth (* 100 1024 1024))
                (format "Racket heap grew by ~a bytes after 100 cycles" growth))))
