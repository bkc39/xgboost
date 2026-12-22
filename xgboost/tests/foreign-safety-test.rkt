#lang racket/base

;; Regression tests for the FFI-safety fixes in the foreign layer: buffer
;; addresses that must survive a collection, borrowed pointers that must not
;; outlive their handle, and the log sink.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/unsafe
                    _float malloc memset ptr-set! register-finalizer
                    void/reference-sink)
           (only-in ffi/unsafe/atomic in-atomic-mode?)
           ffi/vector
           json
           (only-in polars dataframe series)
           (only-in racket/generator generator yield)
           (only-in racket/list append-map splitf-at)
           rackunit
           (only-in "../core/dataframe.rkt" dataframe->dmatrix)
           "../foreign.rkt"
           (only-in (submod "../foreign.rkt" unsafe) booster-free! dmatrix-free!)
           (only-in "../foreign/array-interface.rkt"
                    array-interface->f32vector
                    f32-array-interface)
           (only-in "../foreign/pointer.rkt"
                    cblock->f32vector
                    current-pointer-window-hook
                    with-borrowed)
           (only-in "../foreign/raw.rkt" xgb-booster-update-one-iter/raw))

  (define (churn-collector!)
    (collect-garbage 'minor)
    (collect-garbage 'major)
    (for ([_ (in-range 4000)])
      (make-f32vector 64 -7.0)))

  (define (collect-and-finalize!)
    (for ([_ (in-range 3)])
      (collect-garbage 'major)
      (sleep 0)))

  (test-case "array-interface JSON still addresses its data after a collection"
    (define expected (for/list ([i (in-range 64)]) (exact->inexact i)))
    (define json (f32-array-interface (list->f32vector expected) '(64)))
    (churn-collector!)
    (check-equal? (f32vector->list (array-interface->f32vector json)) expected)
    (void/reference-sink json))

  (test-case "a buffer of several megabytes stays where its JSON says"
    (define count (expt 2 20))
    (define json (f32-array-interface (make-f32vector count 1.5) (list count)))
    (churn-collector!)
    (check-equal? (apply + (f32vector->list (array-interface->f32vector json))) (* 1.5 count))
    (void/reference-sink json))

  ;; Encoding this many bytes takes several collections.
  (test-case "a hundred thousand long feature names reach XGBoost intact"
    (define count 100000)
    (define padding (make-string 200 #\-))
    (define names
      (for/list ([i (in-range count)]) (string-append (number->string i) padding)))
    (define dm (dmatrix-create-from-mat (make-f32vector count 1.0) 1 count))
    (dmatrix-set-feature-info! dm "feature_name" names)
    (check-true (equal? (dmatrix-get-feature-info dm "feature_name") names))
    (define b (booster-create (list dm)))
    (booster-set-feature-info! b "feature_name" names)
    (check-true (equal? (booster-get-feature-info b "feature_name") names)))

  (define nrow 12)
  (define (features)
    (list->f32vector
     (for*/list ([r (in-range nrow)] [c (in-range 2)])
       (exact->inexact (+ (* 3 (modulo r 3)) c (/ r 10))))))

  (define labels
    (for/list ([r (in-range nrow)]) (exact->inexact (modulo r 3))))

  (define (make-booster params)
    (define dm (dmatrix-create-from-mat (features) nrow 2))
    (dmatrix-set-float-info! dm "label" (list->f32vector labels))
    (define b (booster-create (list dm)))
    (for ([param (in-list `(("nthread" "1") ,@params))])
      (apply booster-set-param! b param))
    (for ([i (in-range 5)])
      (booster-update-one-iter! b i dm))
    (values b dm))

  (define (make-multiclass-booster)
    (make-booster '(("objective" "multi:softprob") ("num_class" "3"))))

  (define (make-regression-booster)
    (make-booster '(("objective" "reg:squarederror"))))

  (define csr-indptr (for/list ([r (in-inclusive-range 0 nrow)]) (* 2 r)))
  (define csr-indices (for*/list ([_r (in-range nrow)] [c (in-range 2)]) c))
  (define csc-indptr (list 0 nrow (* 2 nrow)))
  (define csc-indices (for*/list ([_c (in-range 2)] [r (in-range nrow)]) r))

  (define (columns)
    (define cells (features))
    (for/list ([c (in-range 2)])
      (list->f32vector (for/list ([r (in-range nrow)])
                         (f32vector-ref cells (+ (* 2 r) c))))))

  (define (columns-end-to-end)
    (list->f32vector (append-map f32vector->list (columns))))

  ;; Collects in one window: 0 is between building the JSON and the native
  ;; call, 1 between a prediction's size probe and its retry.
  (define (call-with-collection-in window thunk)
    (define fired 0)
    (begin0
      (parameterize ([current-pointer-window-hook
                      (lambda ()
                        (when (= fired window)
                          (churn-collector!))
                        (set! fired (add1 fired)))])
        (thunk))
      (check-true (> fired window))))

  (define in-place-predictions
    (hash "dense" (lambda (b) (booster-predict-from-dense b (features) nrow 2))
          "CSR" (lambda (b)
                  (booster-predict-from-csr b
                                            (list->u64vector csr-indptr)
                                            (list->u32vector csr-indices)
                                            (features)
                                            2))
          "columnar" (lambda (b) (booster-predict-from-columnar b (columns)))))

  (for* ([(layout predict-in-place) (in-hash in-place-predictions)]
         [(where window outputs make)
          (in-parallel '("the call" "the call" "the rc=2 retry")
                       '(0 0 1)
                       '(1 3 3)
                       (list make-regression-booster
                             make-multiclass-booster
                             make-multiclass-booster))])
    (test-case (format "in-place ~a prediction of ~a outputs survives a collection before ~a"
                       layout outputs where)
      (define-values (b dm) (make))
      (define expected (f32vector->list (booster-predict b dm)))
      (check-equal? (length expected) (* outputs nrow))
      (define got (call-with-collection-in window (lambda () (predict-in-place b))))
      (check-equal? (f32vector->list got) expected)))

  (define dmatrix-constructors
    (hash "dense" (lambda () (dmatrix-create-from-dense (features) nrow 2))
          "CSR" (lambda ()
                  (dmatrix-create-from-csr (list->u64vector csr-indptr)
                                           (list->u32vector csr-indices)
                                           (features)
                                           2))
          "CSC" (lambda ()
                  (dmatrix-create-from-csc (list->u64vector csc-indptr)
                                           (list->u32vector csc-indices)
                                           (columns-end-to-end)
                                           nrow))
          "columnar" (lambda () (dmatrix-create-from-columnar (columns)))
          "DataFrame" (lambda ()
                        (dataframe->dmatrix
                         (dataframe (for/list ([column (in-list (columns))]
                                               [name (in-list '("a" "b"))])
                                      (series (f32vector->list column) #:name name)))))))

  (for ([(source make) (in-hash dmatrix-constructors)])
    (test-case (format "a DMatrix from ~a data survives a collection before the call" source)
      (define expected (dmatrix->list (dmatrix-create-from-mat (features) nrow 2)))
      (check-equal? (dmatrix->list (call-with-collection-in 0 make)) expected)))

  (test-case "setting uint info survives a collection before the call"
    (define dm (dmatrix-create-from-mat (features) nrow 2))
    (call-with-collection-in 0 (lambda () (dmatrix-set-uint-info! dm "group" (u32vector 3 4 5))))
    (check-equal? (u32vector->list (dmatrix-get-uint-info dm "group_ptr")) '(0 3 7 12)))

  (define (predictions-after-custom-gradients train!)
    (define-values (b dm) (make-regression-booster))
    (train! (lambda ()
              (booster-train-one-iter! b 5 dm
                                       (list->f32vector (map - labels))
                                       (make-f32vector nrow 1.0))))
    (f32vector->list (booster-predict b dm)))

  (test-case "training on custom gradients survives a collection before the call"
    (check-equal? (predictions-after-custom-gradients
                   (lambda (train) (call-with-collection-in 0 train)))
                  (predictions-after-custom-gradients (lambda (train) (train)))))

  ;; A stand-in handle that owns `n` floats and poisons them when finalized,
  ;; as XGDMatrixFree does to a DMatrix's info vectors.
  (define (make-owner n)
    (define mem (malloc (* 4 n) 'raw))
    (for ([i (in-range n)]) (ptr-set! mem _float i (exact->inexact i)))
    (define owner (vector mem))
    (register-finalizer owner (lambda (_o) (memset mem 255 (* 4 n))))
    owner)

  (test-case "a borrowed pointer is copied before its owner can be finalized"
    (define n 16)
    (define got
      (parameterize ([current-pointer-window-hook collect-and-finalize!])
        (define owner (make-owner n))
        (with-borrowed owner ([(ptr) (vector-ref owner 0)])
          (cblock->f32vector ptr n))))
    (check-equal? (f32vector->list got)
                  (for/list ([i (in-range n)]) (exact->inexact i))))

  (define (trained-dmatrix)
    (define-values (_b dm) (make-multiclass-booster))
    dm)

  (test-case "quantile cuts are copied before their DMatrix can be finalized"
    (define kept (trained-dmatrix))
    (define-values (want-indptr want-data) (dmatrix-get-quantile-cut kept))
    (check-true (positive? (f32vector-length want-data)))
    (define-values (indptr data)
      (parameterize ([current-pointer-window-hook collect-and-finalize!])
        (dmatrix-get-quantile-cut (trained-dmatrix))))
    (check-equal? (u64vector->list indptr) (u64vector->list want-indptr))
    (check-equal? (f32vector->list data) (f32vector->list want-data))
    (void/reference-sink kept))

  (test-case "float info is copied before its DMatrix can be finalized"
    (define got
      (parameterize ([current-pointer-window-hook collect-and-finalize!])
        (define dm (dmatrix-create-from-mat (features) nrow 2))
        (dmatrix-set-float-info! dm "label" (list->f32vector labels))
        (dmatrix-get-float-info dm "label")))
    (check-equal? (f32vector->list got) labels))

  (test-case "uint info is copied before its DMatrix can be finalized"
    (define got
      (parameterize ([current-pointer-window-hook collect-and-finalize!])
        (define dm (dmatrix-create-from-mat (features) nrow 2))
        (dmatrix-set-uint-info! dm "group" (u32vector 3 3 3 3))
        (dmatrix-get-uint-info dm "group_ptr")))
    (check-equal? (u32vector->list got) '(0 3 6 9 12)))

  (test-case "pointer-parsing helpers are not exported by xgboost/foreign"
    (for ([name (in-list '(array-interface->f32vector
                           array-interface->u64vector
                           dmatrix-create-from-dense-array-interface
                           dmatrix-set-info-from-interface!))])
      (check-exn exn:fail?
                 (lambda () (dynamic-require 'xgboost/foreign name))
                 (symbol->string name))))

  (test-case "the raw log-callback registration is not exported"
    (check-exn exn:fail?
               (lambda ()
                 (dynamic-require 'xgboost/foreign/raw 'xgb-register-log-callback/raw))))

  (test-case "array-interface parsing rejects a negative shape or gapped strides"
    (for ([fields (in-list '(((shape . (0 -1)))
                             ((shape . (0 2)) (strides . (16 8)))))])
      (define interface
        (jsexpr->string
         (make-immutable-hasheq `((data . (0 #f)) (typestr . "<f4") ,@fields))))
      (check-exn #rx"malformed array interface"
                 (lambda () (array-interface->f32vector interface))
                 interface)))

  (define (call-with-log-callback callback thunk)
    (dynamic-wind
      (lambda () (xgboost-register-log-callback! callback))
      thunk
      (lambda () (xgboost-register-log-callback! #f))))

  (define unused-parameter
    '(("verbosity" "1") ("validate_parameters" "1") ("xgbcompat_unused" "1")))

  (define (set-unused-parameter! b)
    (for ([param (in-list unused-parameter)])
      (apply booster-set-param! b param)))

  (define (train-with-unused-parameter)
    (define-values (b dm) (make-multiclass-booster))
    (set-unused-parameter! b)
    (booster-update-one-iter! b 5 dm)
    b)

  (define (mentions-unused? lines)
    (for/or ([line (in-list lines)])
      (regexp-match? #rx"xgbcompat_unused" line)))

  (test-case "log lines reach the callback after the native call, outside atomic mode"
    (define seen '())
    (call-with-log-callback
     (lambda (line)
       (churn-collector!)
       (set! seen (cons (cons line (in-atomic-mode?)) seen)))
     train-with-unused-parameter)
    (check-true (mentions-unused? (map car seen)))
    (check-equal? (filter cdr seen) '()))

  (test-case "unregistering releases the callback and stops delivery to it"
    (define released-calls 0)
    (define weak
      (make-weak-box (lambda (_line) (set! released-calls (add1 released-calls)))))
    (define lines '())
    (call-with-log-callback
     (lambda (line) (set! lines (cons line lines)))
     (lambda ()
       (xgboost-register-log-callback! (weak-box-value weak))
       (xgboost-register-log-callback! #f)
       (xgboost-register-log-callback! (lambda (line) (set! lines (cons line lines))))
       (train-with-unused-parameter)))
    (check-equal? released-calls 0)
    (check-true (mentions-unused? lines))
    (collect-garbage 'major)
    (check-false (weak-box-value weak)))

  (struct sink-failure (index))

  (define raised-lines 0)

  (define (raising-callback _line)
    (define index raised-lines)
    (set! raised-lines (add1 index))
    (raise (sink-failure index)))

  (test-case "a raising callback does not mask the native call's own error"
    (define-values (b _dm) (make-multiclass-booster))
    (set-unused-parameter! b)
    (set! raised-lines 0)
    (call-with-log-callback
     raising-callback
     (lambda ()
       (check-exn #rx"booster-predict-from-dense: FFI call failed"
                  (lambda ()
                    (booster-predict-from-dense b (make-f32vector nrow 1.0) nrow 1)))))
    (check-true (positive? raised-lines)))

  (test-case "a raising callback gets every line, then its first raise propagates"
    (define-values (b dm) (make-multiclass-booster))
    (set-unused-parameter! b)
    (booster-set-param! b "verbosity" "3")
    (set! raised-lines 0)
    (check-exn (lambda (e) (and (sink-failure? e) (zero? (sink-failure-index e))))
               (lambda ()
                 (call-with-log-callback
                  raising-callback
                  (lambda () (booster-update-one-iter! b 5 dm)))))
    (xgboost-set-global-config! (jsexpr->string #hasheq((verbosity . 1))))
    (check-true (> raised-lines 1))
    (check-equal? (booster-boosted-rounds b) 6))

  (test-case "a line logged during an rc=0 prediction is delivered before it returns"
    (define-values (b dm) (make-regression-booster))
    (set-unused-parameter! b)
    (define seen '())
    (call-with-log-callback
     (lambda (line) (set! seen (cons line seen)))
     (lambda ()
       (check-equal? (f32vector-length (booster-predict b dm)) nrow)
       (check-true (mentions-unused? seen)))))

  (define (log-unused-line! b dm)
    (set-unused-parameter! b)
    (booster-predict b dm))

  (define (mentions-nested? line)
    (regexp-match? #rx"xgbcompat_nested" line))

  (test-case "a nested call's lines reach the callback after the outer call's"
    (define-values (b dm) (make-multiclass-booster))
    (define-values (nested-b nested-dm) (make-regression-booster))
    (set-unused-parameter! b)
    (booster-set-param! b "verbosity" "3")
    (booster-set-param! nested-b "validate_parameters" "1")
    (booster-set-param! nested-b "xgbcompat_nested" "1")
    (define seen '())
    (call-with-log-callback
     (lambda (line)
       (define first? (null? seen))
       (set! seen (cons line seen))
       (xgboost-get-global-config)
       (when first?
         (booster-predict nested-b nested-dm)
         (set! seen (cons 'nested-call-returned seen))))
     (lambda () (booster-update-one-iter! b 5 dm)))
    (xgboost-set-global-config! (jsexpr->string #hasheq((verbosity . 1))))
    (check-match (reverse seen)
                 (list (? string?) 'nested-call-returned after ...)
                 (let-values ([(outer nested) (splitf-at after (lambda (line)
                                                                 (not (mentions-nested? line))))])
                   (and (pair? outer) (pair? nested) (andmap mentions-nested? nested)))))

  (test-case "a callback whose every nested call logs terminates"
    (define-values (b dm) (make-regression-booster))
    (define-values (nested-b nested-dm) (make-regression-booster))
    (set-unused-parameter! b)
    (define calls 0)
    (define worker
      (thread
       (lambda ()
         (call-with-log-callback
          (lambda (_line)
            (set! calls (add1 calls))
            (log-unused-line! nested-b nested-dm))
          (lambda () (booster-predict b dm))))))
    (define finished (sync/timeout 30 worker))
    (kill-thread worker)
    (xgboost-register-log-callback! #f)
    (check-not-false finished)
    (check-true (> calls 1)))

  (define (queue-unused-line!)
    (define-values (b dm) (make-regression-booster))
    (set-unused-parameter! b)
    (check-equal? (xgb-booster-update-one-iter/raw b 5 dm) 0))

  ;; What `read` returns when a log callback runs `mutate!` before it returns.
  (define (read-under-callback read mutate!)
    (define mutated? #f)
    (define got
      (call-with-log-callback
       (lambda (_line)
         (unless mutated?
           (set! mutated? #t)
           (mutate!)))
       (lambda ()
         (queue-unused-line!)
         (read))))
    (check-true mutated?)
    got)

  (test-case "a log callback may yield between a prediction's size probe and its retry"
    (define-values (b dm) (make-multiclass-booster))
    (define expected (f32vector->list (booster-predict b dm)))
    (define predict
      (generator ()
        (call-with-log-callback
         (lambda (_line)
           (yield 'suspended)
           (void))
         (lambda ()
           (queue-unused-line!)
           (f32vector->list (booster-predict-from-dense b (features) nrow 2))))))
    (check-equal? (predict) 'suspended)
    (for ([_ (in-range 200)])
      (dmatrix-create-from-mat (make-f32vector (* 2 nrow) 9.0) nrow 2))
    (check-equal? (predict) expected))

  (test-case "float info is copied before a log callback can change it"
    (define dm (dmatrix-create-from-mat (features) nrow 2))
    (dmatrix-set-float-info! dm "label" (list->f32vector labels))
    (define got
      (read-under-callback
       (lambda () (dmatrix-get-float-info dm "label"))
       (lambda () (dmatrix-set-float-info! dm "label" (make-f32vector nrow 9.0)))))
    (check-equal? (f32vector->list got) labels))

  (test-case "uint info is copied before a log callback can change it"
    (define dm (dmatrix-create-from-mat (features) nrow 2))
    (dmatrix-set-uint-info! dm "group" (u32vector 3 3 3 3))
    (define got
      (read-under-callback
       (lambda () (dmatrix-get-uint-info dm "group_ptr"))
       (lambda () (dmatrix-set-uint-info! dm "group" (u32vector 1 1 5 5)))))
    (check-equal? (u32vector->list got) '(0 3 6 9 12)))

  (test-case "quantile cuts are copied before a log callback can change them"
    (define dm (trained-dmatrix))
    (define (cut)
      (define-values (indptr data) (dmatrix-get-quantile-cut dm))
      (list (u64vector->list indptr) (f32vector->list data)))
    (define want (cut))
    (define (overwrite-cut!)
      (dmatrix-set-feature-info! dm "feature_type" '("c" "c"))
      (cut))
    ;; The size query delivers the first line, which queues one for the copy.
    (define lines 0)
    (define got
      (call-with-log-callback
       (lambda (_line)
         (set! lines (add1 lines))
         (case lines
           [(1) (queue-unused-line!)]
           [(2) (overwrite-cut!)]
           [else (void)]))
       (lambda ()
         (queue-unused-line!)
         (cut))))
    (check-true (> lines 1))
    (check-equal? got want))

  (define (dmatrix-releaser)
    (define dm (dmatrix-create-from-mat (features) nrow 2))
    (lambda () (dmatrix-free! dm)))

  (define (booster-releaser)
    (define b (booster-create '()))
    (lambda () (booster-free! b)))

  (for ([(name make-call) (in-hash (hash "dmatrix-free!" dmatrix-releaser
                                         "booster-free!" booster-releaser
                                         "xgboost-version" (lambda () xgboost-version)))])
    (test-case (format "~a delivers lines queued before it" name)
      (define seen '())
      (call-with-log-callback
       (lambda (line) (set! seen (cons line seen)))
       (lambda ()
         (define call (make-call))
         (queue-unused-line!)
         (check-equal? seen '())
         (call)
         (check-true (mentions-unused? seen)))))))
