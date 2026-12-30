#lang racket/base

(module+ test
  (require "test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/file display-to-file)
           racket/list
           rackunit
           (only-in threading ~>)
           (prefix-in ffi: "../foreign.rkt")
           (only-in "../foreign/array-interface.rkt" pinned-buffer-count)
           "../main.rkt"
           (only-in "../tests/fixtures.rkt" call-with-temporary-directory process-memory)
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

  (test-case "a slice of trees of several outputs outlives those of its parent"
    (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
    (define (fit . params)
      (train rows
             #:labels '(0 1 2 0)
             #:rounds 4
             #:params (append params '((verbosity . 0) (min_child_weight . 0)))))
    (define (copy b)
      (model-bytes->booster (booster->model-bytes b)))
    (define trained
      (fit '(multi_strategy . multi_output_tree) '(objective . "multi:softprob") '(num_class . 3)))
    (define other (fit))
    (define parents (for/list ([_ (in-range 10)]) (copy trained)))
    (define slices (for/list ([parent (in-list parents)]) (booster-slice parent 0 2)))
    (for-each booster-reset! parents)
    (for ([_ (in-range 50)])
      (copy other))
    (define expected (predict (booster-slice trained 0 2) rows))
    (for ([slice (in-list slices)])
      (check-equal? (predict slice rows) expected)))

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
    (define-values (_preds shape) (ffi:booster-predict b dm2))
    (check-equal? shape '(2)))

  (test-case "every kind of input gives back its buffers and DMatrices"
    (define rows '((1.0 2.0 +nan.0) (2.0 +nan.0 0.5) (3.0 1.0 2.0)))
    (define ys '(1.0 2.0 3.0))
    (define group '(1 1 1))
    (define model (train rows #:labels ys #:rounds 1 #:verbosity 0))
    (define-values (indptr indices entries) (rows->csr rows))
    (define-values (column-indptr row-indices column-entries) (rows->csc rows))
    (define columns (rows->columns rows))
    (define make-matrix
      (list* (lambda () (csr->dmatrix indptr indices entries 3 #:labels ys #:group group))
             (lambda ()
               (csc->dmatrix column-indptr row-indices column-entries 3 #:labels ys #:group group))
             (lambda () (columns->dmatrix columns #:labels ys #:group group))
             (for/list ([k (in-list data-kinds)])
               (define-values (X ncol) (kind-input k rows))
               (lambda () (dmatrix X #:ncol ncol #:labels ys #:weights ys #:group group)))))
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

  (test-case "matrices with one or two labels for each row give back their memory"
    (define nrow 20000)
    (define X (make-f32vector nrow 1.5))
    (for ([labels (in-list (list (make-vector nrow 1.0) (make-vector nrow '(1.0 2.0))))])
      (define (make-and-drop n)
        (begin0 (for/list ([_ (in-range n)])
                  (define dm (dmatrix X #:ncol 1 #:labels labels))
                  (dmatrix-set-label! dm labels)
                  (make-weak-box dm))
                (force-gc!)))
      (make-and-drop 100)
      (define buffers (pinned-buffer-count))
      (define memory (process-memory "VmRSS:"))
      (define matrices (append* (for/list ([_ (in-range 4)]) (make-and-drop 100))))
      (check-equal? (count weak-box-value matrices) 0)
      (check-equal? (pinned-buffer-count) buffers)
      (define labels-per-row (~> labels (vector-ref 0) flatten length))
      (define size-of-labels (quotient (* 4 nrow labels-per-row) 1024))
      (when memory
        (check < (- (process-memory "VmRSS:") memory) (* 100 size-of-labels)))))

  (test-case "training with callbacks gives back its models and DMatrices, also when it fails"
    (define rows '((1.0 2.0) (2.0 1.0) (3.0 0.5) (0.5 3.0)))
    (define ys '(3.0 5.0 6.0 2.0))
    (define objects '())
    (define (note! v)
      (set! objects (cons (make-weak-box v) objects)))
    (define (note-scores! model _round scores)
      (note! scores)
      (note! (booster-eval-history model)))
    ;; The callbacks stay reachable after every training, as a caller may keep them.
    (define (callbacks-with dir)
      (list (training-callback #:before-training note! #:after-iteration note-scores!)
            (early-stopping #:rounds 2 #:save-best? #t)
            (learning-rate-scheduler (lambda (_round) 0.2))
            (training-checkpoint dir #:interval 2)))
    (define (failing _model round _scores)
      (when (= round 2)
        (raise 'failed)))
    (define (cycle callbacks)
      (define dtrain (dmatrix rows #:labels ys #:group '(2 2)))
      (define deval (dmatrix rows #:labels (reverse ys) #:group '(1 3)))
      (note! dtrain)
      (note! deval)
      (define (fit from)
        (define (metric-fn predictions dm)
          (note! dm)
          (cons "first" (f32vector-ref predictions 0)))
        (train dtrain #:rounds 4 #:evals (list (cons "eval" deval)) #:from from
               #:metric-fn metric-fn #:callbacks callbacks
               #:verbose-eval #f #:verbosity 0))
      (define model (fit #f))
      (note! model)
      (note! (fit model)))
    (force-gc!)
    (define baseline (pinned-buffer-count))
    (call-with-temporary-directory
     (lambda (dir)
       (define callbacks (callbacks-with dir))
       (define failing-callbacks
         (append callbacks (list (training-callback #:before-iteration failing))))
       (for ([_ (in-range 20)])
         (cycle callbacks)
         (check-equal? (with-handlers ([symbol? values]) (cycle failing-callbacks)) 'failed))
       (force-gc!)
       (check-equal? (pinned-buffer-count) baseline)
       (check-true (> (length objects) 400))
       (check-equal? (count weak-box-value objects) 0)
       (check-equal? (length callbacks) 4))))

  (test-case "in-place predictions do not keep their base margin"
    (define rows '((1.0 2.0 0.5) (2.0 1.0 0.5) (3.0 1.0 2.0)))
    (define model (train rows #:labels '(1.0 2.0 3.0) #:rounds 1 #:verbosity 0))
    (define-values (indptr indices entries) (rows->csr rows))
    (define columns (rows->columns rows))
    (define margins
      (for/list ([_ (in-range 100)])
        (define margin (f32vector 0.5 1.5 2.5))
        (inplace-predict model rows #:base-margin margin)
        (inplace-predict-csr model indptr indices entries 3 #:base-margin margin)
        (inplace-predict-columns model columns #:base-margin margin)
        (make-weak-box margin)))
    (force-gc!)
    (check-equal? (count weak-box-value margins) 0))

  (define (reset-peak-memory!)
    (and (file-exists? "/proc/self/clear_refs")
         (with-handlers ([exn:fail:filesystem? (lambda (_e) #f)])
           (display-to-file "5" "/proc/self/clear_refs" #:exists 'append)
           (< (- (process-memory "VmHWM:") (process-memory "VmRSS:")) 4096))))

  (define (peak-growth thunk)
    (force-gc!)
    (reset-peak-memory!)
    (define before (process-memory "VmRSS:"))
    (thunk)
    (- (process-memory "VmHWM:") before))

  (cond
    [(reset-peak-memory!)
     (test-case "in-place predictions do not copy their input"
       (define-values (nrow ncol) (values 2000000 10))
       (define model
         (train '((0.0 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0)
                  (1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 0.0))
                #:labels '(0.0 1.0) #:rounds 1 #:verbosity 0))
       (define cells (make-f32vector (* nrow ncol) 1.5))
       (define indices (make-u32vector (* nrow ncol) 3))
       (define indptr (make-u64vector (add1 nrow)))
       (for ([i (in-range (add1 nrow))])
         (u64vector-set! indptr i (* ncol i)))
       (define half-the-input (quotient (* 4 nrow ncol) (* 2 1024)))
       (define (check-growth predict)
         (predict)
         (check < (peak-growth predict) half-the-input))
       (check-growth
        (lambda () (inplace-predict model cells #:ncol ncol #:as 'f32vector)))
       (check-growth
        (lambda () (inplace-predict-csr model indptr indices cells ncol #:as 'f32vector))))]
    [else (displayln "skipped: this system does not let a process reset its peak memory")])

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
