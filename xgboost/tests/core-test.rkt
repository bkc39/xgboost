#lang racket/base

;; Integration tests for the high-level `xgboost` (core) API: DMatrix
;; construction, training, prediction, persistence, and metadata.

(module+ test
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           json
           racket/file
           (only-in racket/flonum flvector)
           (only-in racket/list first last make-list remove-duplicates second)
           racket/match
           (only-in racket/port with-output-to-string)
           rackunit
           (prefix-in ffi: "../foreign.rkt")
           "../foreign/raw.rkt"
           "../main.rkt")

  (check-regexp-match #rx"^[0-9]+\\.[0-9]+\\.[0-9]+$" (xgboost-version))
  (check-pred hash? (string->jsexpr (xgboost-build-info)))
  (check-true (procedure? xgb-version/raw))
  (check-true (procedure? ffi:xgboost-version))
  (check-pred boolean? (cuda-available?))

  (test-case "the settings of the process are read back, and restored"
    (define (settings)
      (string->jsexpr (xgboost-global-config)))
    (define saved (xgboost-global-config))
    (define before (settings))
    (dynamic-wind
      void
      (lambda ()
        (xgboost-set-global-config! "{\"verbosity\": 0}")
        (check-equal? (hash-ref (settings) 'verbosity) 0))
      (lambda () (xgboost-set-global-config! saved)))
    (check-equal? (settings) before))

  (test-case "dmatrix-show prints to the current port"
    (check-regexp-match #rx"4.*3.*label"
                        (with-output-to-string
                          (lambda ()
                            (dmatrix-show (dmatrix '((1 2 3) (4 5 6) (7 8 9) (0 1 2))
                                                   #:labels '(3.5 3.5 6.5 2)))))))

  (test-case "dmatrix accepts list rows and labels"
    (define dm (dmatrix '((1 2) (3 4) (5 6)) #:labels '(1 2 3)))
    (check-pred dmatrix? dm)
    (check-equal? (ffi:dmatrix-nrow dm) 3)
    (check-equal? (ffi:dmatrix-ncol dm) 2)
    (check-equal? (f32vector->list (ffi:dmatrix-get-float-info dm "label"))
                  '(1.0 2.0 3.0)))

  (test-case "dmatrix accepts vector rows, flvectors, and f32vectors"
    (define dm1 (dmatrix (vector (vector 1 2) (vector 3 4))
                         #:weights (vector 1.0 0.5)))
    (check-equal? (ffi:dmatrix-nrow dm1) 2)
    (check-equal? (ffi:dmatrix-ncol dm1) 2)
    (define dm2 (dmatrix (flvector 1.0 2.0 3.0 4.0 5.0 6.0) #:ncol 3))
    (check-equal? (ffi:dmatrix-nrow dm2) 2)
    (check-equal? (ffi:dmatrix-ncol dm2) 3)
    (define dm3 (dmatrix (f32vector 1.0 2.0 3.0 4.0) #:ncol 1))
    (check-equal? (ffi:dmatrix-nrow dm3) 4)
    (check-equal? (ffi:dmatrix-ncol dm3) 1))

  (test-case "train and predict regression"
    (define dm
      (dmatrix '((1.0 2.0 0.5)
                 (2.0 1.0 1.5)
                 (3.0 0.5 0.0)
                 (0.5 3.0 2.0)
                 (4.0 2.0 1.0)
                 (1.5 1.5 0.5)
                 (2.5 3.5 1.5)
                 (0.0 1.0 0.0))
               #:labels '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0)))
    (define b (train dm
                     #:params '((objective . "reg:squarederror")
                                (max_depth . 3)
                                (eta . 0.1)
                                (verbosity . 0))
                     #:rounds 20))
    (define preds (predict b dm))
    (check-equal? (length preds) 8)
    (check-true (andmap real? preds))
    (define line (booster-eval-one-iter b 19 (list (cons "train" dm))))
    (check-true (hash-has-key? (parse-eval-line line) "train-rmse"))
    (check-equal? (booster-cache b) (list dm)))

  (test-case "an infinite parameter is sent as XGBoost reads it"
    (define rows '((1.0) (2.0) (3.0) (4.0)))
    (define (fit . params)
      (train rows
             #:labels '(1 2 3 4)
             #:params (list* '(min_child_weight . 0) '(reg_lambda . 0) params)
             #:rounds 1))
    (check-equal? (length (remove-duplicates (predict (fit) rows))) 4)
    (for ([infinite (in-list (list +inf.0 (/ (expt 10 400) 3)))])
      (check-equal? (length (remove-duplicates (predict (fit (cons 'gamma infinite)) rows))) 1))
    (check-exn #rx"value -inf for Parameter max_delta_step"
               (lambda () (fit '(max_delta_step . -inf.0)))))

  (test-case "binary classification probabilities"
    (define dm
      (dmatrix '((0 0) (0 1) (1 0) (1 1) (2 1) (2 2))
               #:labels '(0 0 0 1 1 1)))
    (define b (train dm
                     #:objective "binary:logistic"
                     #:eval-metric "logloss"
                     #:max-depth 2
                     #:eta 0.3
                     #:verbosity 0
                     #:rounds 10))
    (for ([p (in-list (predict b dm))])
      (check-true (<= 0.0 p 1.0))))

  (test-case "multi:softprob gives each row its probabilities"
    (define dm
      (dmatrix '((0 0) (0 1) (1 0) (3 3) (3 4) (4 3))
               #:labels '(0 0 0 1 1 1)))
    (define b (train dm
                     #:objective "multi:softprob"
                     #:num-class 2
                     #:max-depth 2
                     #:eta 0.2
                     #:verbosity 0
                     #:rounds 5))
    (define probabilities (predict b dm))
    (check-equal? (map length probabilities) (make-list 6 2))
    (for ([row (in-list probabilities)])
      (check-= (apply + row) 1.0 1e-6)))

  (test-case "save and load model"
    (define dm (dmatrix '((1) (2) (3) (4)) #:labels '(1 2 3 4)))
    (define b (train dm
                     #:objective "reg:squarederror"
                     #:verbosity 0
                     #:rounds 5))
    (define base (predict b dm))
    (define tmp (make-temporary-file "xgboost-~a.json"))
    (dynamic-wind
      void
      (lambda ()
        (save-model b tmp)
        (define b2 (load-model tmp))
        (check-equal? (predict b2 dm) base))
      (lambda () (when (file-exists? tmp) (delete-file tmp))))
    (define b3 (model-bytes->booster (booster->model-bytes b)))
    (check-equal? (predict b3 dm) base)
    (define json (booster->model-bytes b #:format "json"))
    (check-pred hash? (bytes->jsexpr json))
    (define from-json (model-bytes->booster json))
    (check-equal? (booster->model-bytes from-json #:format "json") json)
    (check-equal? (predict from-json dm) base))

  (test-case "csr->dmatrix, csc->dmatrix and columns->dmatrix"
    (define csr (csr->dmatrix
                 (u64vector 0 2 4)
                 (u32vector 0 2 1 2)
                 (f32vector 1.0 3.0 5.0 6.0)
                 3
                 #:missing -1.0))
    (check-equal? (dmatrix-rows csr) 2)
    (check-equal? (dmatrix-cols csr) 3)
    (define csc (csc->dmatrix
                 (u64vector 0 1 2 4)
                 (u32vector 0 1 0 1)
                 (f32vector 1.0 5.0 3.0 6.0)
                 2
                 #:missing -1.0))
    (check-equal? (dmatrix-rows csc) 2)
    (check-equal? (dmatrix-cols csc) 3)
    (for ([sparse (in-list (list csr csc))])
      (check-equal? (dmatrix->list sparse) '((1.0 +nan.0 3.0) (+nan.0 5.0 6.0))))
    (define cols (columns->dmatrix
                  (list (f32vector 1.0 4.0)
                        (f32vector 2.0 5.0)
                        (f32vector 3.0 6.0))))
    (check-equal? (dmatrix-rows cols) 2)
    (check-equal? (dmatrix-cols cols) 3)
    (check-equal? (dmatrix->list cols)
                  '((1.0 2.0 3.0) (4.0 5.0 6.0))))

  (test-case "dmatrix-slice and dmatrix-save-binary! round-trip via URI"
    (define dm
      (dmatrix '((1.0 2.0) (3.0 4.0) (5.0 6.0))))
    (define sliced (dmatrix-slice dm '(2 0)))
    (check-equal? (dmatrix->list sliced) '((5.0 6.0) (1.0 2.0)))
    (define tmp (make-temporary-file "xgboost-slice-~a.buffer"))
    (when (file-exists? tmp) (delete-file tmp))
    (dynamic-wind
      void
      (lambda ()
        (dmatrix-save-binary! sliced tmp)
        (define loaded (uri->dmatrix tmp))
        (check-equal? (dmatrix->list loaded) '((5.0 6.0) (1.0 2.0)))
        (check-equal? (dmatrix-rows loaded) 2)
        (check-equal? (dmatrix-cols loaded) 2))
      (lambda () (when (file-exists? tmp) (delete-file tmp)))))

  (test-case "dmatrix-slice needs a weight for each row or for each query"
    (define rows (for/list ([i (in-range 6)]) (list (exact->inexact i))))
    (define (slice-weights dm)
      (dmatrix-weight (dmatrix-slice dm '(5 0) #:allow-groups? #t)))
    (define ranked (dmatrix rows #:group '(4 2) #:weights '(1.0 2.0)))
    (check-equal? (slice-weights ranked) '())
    (dmatrix-set-group! ranked '(2 2 2))
    (check-exn #rx"^dmatrix-slice: the weights are neither.*weights: 2.*rows: 6.*queries: 3"
               (lambda () (slice-weights ranked)))
    (define weighted (dmatrix rows #:weights '(1.0 2.0 3.0 4.0 5.0 6.0)))
    (check-equal? (slice-weights weighted) '(6.0 1.0))
    (dmatrix-set-group! weighted '(4 2))
    (check-equal? (slice-weights weighted) '(6.0 1.0)))

  (test-case "uri->dmatrix loads libsvm with #:format"
    (define tmp (make-temporary-file "xgboost-libsvm-~a.txt"))
    (dynamic-wind
      void
      (lambda ()
        (with-output-to-file tmp
          (lambda ()
            (displayln "0 0:1 1:2 2:3")
            (displayln "1 0:4 1:5 2:6"))
          #:exists 'truncate)
        (define dm (uri->dmatrix tmp #:format "libsvm"))
        (check-equal? (dmatrix->list dm) '((1.0 2.0 3.0) (4.0 5.0 6.0)))
        (check-equal? (dmatrix-label dm) '(0.0 1.0)))
      (lambda () (when (file-exists? tmp) (delete-file tmp)))))

  (test-case "the files of a DMatrix are found from the current directory"
    (define dir (make-temporary-directory))
    (dynamic-wind
      void
      (lambda ()
        (parameterize ([current-directory dir])
          (dmatrix-save-binary! (dmatrix '((1.0) (2.0) (3.0))) "rows.dmatrix")
          (check-true (file-exists? (build-path dir "rows.dmatrix")))
          (with-output-to-file "rows.txt" (lambda () (displayln "1 0:7")))
          (check-equal? (map dmatrix-rows (list (uri->dmatrix "rows.dmatrix")
                                                (uri->dmatrix (string->path "rows.dmatrix"))
                                                (uri->dmatrix "rows.txt" #:format "libsvm")
                                                (uri->dmatrix "rows.txt?format=libsvm")))
                        '(3 3 1 1))
          (check-equal? (dmatrix-rows (uri->dmatrix "rows.txt;rows.txt?format=libsvm")) 2)
          (define uri (string-append "file://" (path->string (build-path dir "by-uri.dmatrix"))))
          (dmatrix-save-binary! (dmatrix '((1.0) (2.0))) uri)
          (check-equal? (map dmatrix-rows (list (uri->dmatrix uri) (uri->dmatrix "by-uri.dmatrix")))
                        '(2 2))
          (check-exn #rx"unknown filesystem protocol nothing://"
                     (lambda () (uri->dmatrix "nothing://a/rows.txt" #:format "libsvm")))))
      (lambda () (delete-directory/files dir))))

  (test-case "uri->dmatrix refuses a path that a URI of XGBoost cannot carry"
    (define dir (make-temporary-directory))
    (define (check-load rows character file #:format [fmt #f])
      (define (load) (uri->dmatrix file #:format fmt))
      (if character
          (check-exn (pregexp (format "cannot read a file .*character: \"[~a]\"" character)) load)
          (check-equal? (dmatrix-rows (load)) rows)))
    (dynamic-wind
      void
      (lambda ()
        (for* ([locale (in-list '("" "C"))]
               [names (in-list '(("C#" "#" "#") ("why?" #f "?") ("a;b" #f ";") ("caf\u00E9 \"x\"" #f #f)))])
          (match-define (list directory ends-binary ends-text) names)
          (define directory-path (bytes->path (string->bytes/utf-8 directory)))
          (make-directory (build-path dir directory-path))
          (parameterize ([current-directory dir]
                         [current-locale locale])
            (dmatrix-save-binary! (dmatrix '((1.0) (2.0) (3.0)))
                                  (string-append directory "/rows.dmatrix")))
          (parameterize ([current-directory (build-path dir directory-path)]
                         [current-locale locale])
            (with-output-to-file "rows.txt" (lambda () (displayln "1 0:7")))
            (check-load 3 ends-binary "rows.dmatrix")
            (check-load 1 ends-text "rows.txt?format=libsvm"))
          (parameterize ([current-directory dir]
                         [current-locale locale])
            (check-load 3 ends-binary (string-append directory "/rows.dmatrix"))
            (check-load 3 ends-binary (build-path directory-path "rows.dmatrix"))
            (check-load 1 ends-text (string-append directory "/rows.txt") #:format "libsvm")
            (delete-directory/files (build-path dir directory-path)))))
      (lambda () (delete-directory/files dir))))

  (test-case "dmatrix metadata: named info and feature info round-trip"
    (define dm (dmatrix '((1.0 2.0) (3.0 4.0))))
    (dmatrix-set-label! dm '(0.25 0.75))
    (dmatrix-set-weight! dm (vector 1.0 2.0))
    (dmatrix-set-base-margin! dm (f32vector 0.1 0.2))
    (dmatrix-set-group! dm '(2))
    (dmatrix-set-feature-names! dm '("height" "weight"))
    (dmatrix-set-feature-types! dm '("q" "q"))
    (check-equal? (dmatrix-label dm) '(0.25 0.75))
    (check-equal? (dmatrix-weight dm) '(1.0 2.0))
    (define margin (dmatrix-base-margin dm))
    (check-equal? (length margin) 2)
    (check-true (< (abs (- (first margin) 0.1)) 1e-6))
    (check-true (< (abs (- (second margin) 0.2)) 1e-6))
    (check-equal? (dmatrix-group-ptr dm) '(0 2))
    (check-equal? (dmatrix-feature-names dm) '("height" "weight"))
    (check-equal? (dmatrix-feature-types dm) '("q" "q")))

  (test-case "dmatrix-quantile-cut returns parsed Racket data"
    (define dm
      (dmatrix '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0))
               #:labels '(1.0 3.0 5.0 7.0)))
    (define b (train dm
                     #:objective "reg:squarederror"
                     #:params '((tree_method . "hist"))
                     #:max-depth 2
                     #:verbosity 0
                     #:rounds 1))
    (define-values (indptr data) (dmatrix-quantile-cut dm))
    (check-true (pair? indptr))
    (check-equal? (car indptr) 0)
    (check-true (positive? (last indptr)))
    (check-true (f32vector? data))
    (check-equal? (f32vector-length data) (last indptr))
    (check-equal? (length (predict b dm)) 4))

  (test-case "booster lifecycle: slice, config, reset, num-feature, rounds"
    (define dm
      (dmatrix '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)
                 (4.0 2.0 1.0) (1.5 1.5 0.5) (2.5 3.5 1.5) (0.0 1.0 0.0))
               #:labels '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0)))
    (define b (train dm
                     #:objective "reg:squarederror"
                     #:max-depth 3
                     #:eta 0.1
                     #:verbosity 0
                     #:rounds 8))
    (check-equal? (booster-boosted-rounds b) 8)
    (check-equal? (booster-num-feature b) 3)
    (define sliced (booster-slice b 0 3))
    (check-equal? (booster-boosted-rounds sliced) 3)
    (define config (booster-config b))
    (check-pred hash? (string->jsexpr config))
    (booster-set-config! (booster) config)
    (define copy (model-bytes->booster (booster->model-bytes b)))
    (check-not-equal? (booster-config copy) config)
    (booster-set-config! copy config)
    (check-equal? (booster-config copy) config)
    (booster-reset! b)
    (check-equal? (booster-boosted-rounds b) 8))

  (test-case "booster attrs round-trip"
    (define b (booster))
    (booster-set-attr! b "owner" "racket")
    (booster-set-attr! b "purpose" "example")
    (check-equal? (booster-attr b "owner") "racket")
    (check-equal? (booster-attr b "purpose") "example")
    (check-equal? (sort (booster-attr-names b) string<?) '("owner" "purpose"))
    (booster-delete-attr! b "purpose")
    (check-false (booster-attr b "purpose"))
    (check-equal? (booster-attr-names b) '("owner")))

  (test-case "booster feature info, dump, and feature score"
    (define names '("x0" "x1" "x2"))
    (define types '("q" "q" "q"))
    (define dm
      (dmatrix '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)
                 (4.0 2.0 1.0) (1.5 1.5 0.5) (2.5 3.5 1.5) (0.0 1.0 0.0))
               #:labels '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0)))
    (dmatrix-set-feature-names! dm names)
    (dmatrix-set-feature-types! dm types)
    (define b (train dm
                     #:objective "reg:squarederror"
                     #:max-depth 3
                     #:eta 0.1
                     #:verbosity 0
                     #:rounds 20))
    (booster-set-feature-names! b names)
    (booster-set-feature-types! b types)
    (check-equal? (booster-feature-names b) names)
    (check-equal? (booster-feature-types b) types)
    (check-true (positive? (length (booster-dump b))))
    (define json-dump (booster-dump b #:format "json"))
    (check-true (regexp-match? #rx"\\{" (car json-dump)))
    (define named-dump (booster-dump b #:feature-names names #:feature-types types))
    (check-true (ormap (lambda (s) (regexp-match? #rx"x[0-2]" s)) named-dump))
    (define score (booster-feature-score b #:feature-names names))
    (check-true (pair? (hash-ref score 'features)))
    (check-true (andmap positive? (f32vector->list (hash-ref score 'scores)))))

  (test-case "inplace predict variants match DMatrix predict"
    (define rows
      '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)
        (4.0 2.0 1.0) (1.5 1.5 0.5) (2.5 3.5 1.5) (0.0 1.0 0.0)))
    (define dm (dmatrix rows #:labels '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0)))
    (define b (train dm
                     #:objective "reg:squarederror"
                     #:max-depth 3
                     #:eta 0.1
                     #:verbosity 0
                     #:rounds 20))
    (define base (predict b dm #:as 'f32vector))
    (define dense
      (inplace-predict b rows #:missing -1.0 #:as 'f32vector))
    (define columnar
      (inplace-predict-columns b
                               (list (f32vector 1.0 2.0 3.0 0.5 4.0 1.5 2.5 0.0)
                                     (f32vector 2.0 1.0 0.5 3.0 2.0 1.5 3.5 1.0)
                                     (f32vector 0.5 1.5 0.0 2.0 1.0 0.5 1.5 0.0))
                               #:missing -1.0
                               #:as 'f32vector))
    (define csr
      (inplace-predict-csr b
                           (u64vector 0 3 6 9 12 15 18 21 24)
                           (u32vector 0 1 2 0 1 2 0 1 2 0 1 2 0 1 2 0 1 2 0 1 2 0 1 2)
                           (f32vector 1.0 2.0 0.5 2.0 1.0 1.5 3.0 0.5 0.0
                                      0.5 3.0 2.0 4.0 2.0 1.0 1.5 1.5 0.5
                                      2.5 3.5 1.5 0.0 1.0 0.0)
                           3
                           #:missing -1.0
                           #:as 'f32vector))
    (define (close? xs ys)
      (and (= (f32vector-length xs) (f32vector-length ys))
           (for/and ([i (in-range (f32vector-length xs))])
             (< (abs (- (f32vector-ref xs i) (f32vector-ref ys i))) 1e-6))))
    (check-true (close? dense base))
    (check-true (close? columnar base))
    (check-true (close? csr base)))

  (test-case "train with #:objective-fn improves MSE"
    (define labels '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0))
    (define dm
      (dmatrix '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)
                 (4.0 2.0 1.0) (1.5 1.5 0.5) (2.5 3.5 1.5) (0.0 1.0 0.0))
               #:labels labels))
    (define label-vec (list->f32vector (map exact->inexact labels)))
    (define (squared-error preds _dtrain)
      (define n (f32vector-length preds))
      (define grad (make-f32vector n))
      (define hess (make-f32vector n 1.0))
      (for ([i (in-range n)])
        (f32vector-set! grad i (- (f32vector-ref preds i)
                                  (f32vector-ref label-vec i))))
      (values grad hess))
    (define (mse preds)
      (/ (for/sum ([i (in-range (f32vector-length preds))])
           (define d (- (f32vector-ref preds i) (f32vector-ref label-vec i)))
           (* d d))
         (f32vector-length preds)))
    (define b (train dm
                     #:objective-fn squared-error
                     #:max-depth 3
                     #:eta 0.2
                     #:verbosity 0
                     #:rounds 20))
    (check-true (< (mse (predict b dm #:as 'f32vector)) 3.0)))

  (test-case "booster->bytes / bytes->booster snapshot resumes training"
    (define dm
      (dmatrix '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)
                 (4.0 2.0 1.0) (1.5 1.5 0.5) (2.5 3.5 1.5) (0.0 1.0 0.0))
               #:labels '(3.5 3.5 6.5 2.0 9.0 4.0 7.0 1.0)))
    (define b (train dm
                     #:objective "reg:squarederror"
                     #:max-depth 3
                     #:eta 0.1
                     #:verbosity 0
                     #:rounds 5))
    (define snapshot (booster->bytes b))
    (define restored (bytes->booster snapshot))
    (check-equal? (predict restored dm) (predict b dm)))

  (test-case "a saved model does not keep nthread, and a snapshot does"
    (define b (train '((1.0) (2.0)) #:labels '(0 1) #:rounds 1 #:params '((nthread . 1))))
    (define (threads model)
      (cadr (regexp-match #rx"\"nthread\":\"([0-9]+)\"" (booster-config model))))
    (check-equal? (threads b) "1")
    (check-equal? (threads (model-bytes->booster (booster->model-bytes b))) "0")
    (check-equal? (threads (bytes->booster (booster->bytes b))) "1")))
