#lang racket/base

;; High-level training.
;;
;; `train` builds a booster, from another model if there is one, applies
;; parameters (from a hash/alist plus convenience keywords), and runs `#:rounds`
;; boosting iterations — either the built-in objective or a Racket
;; `#:objective-fn` supplying gradient and Hessian — with callbacks around them.
;; The remaining procedures are thin per-step training calls.

(require (only-in racket/dict in-dict)
         (only-in racket/match match match-define)
         (only-in threading ~>)
         (prefix-in foreign: "../foreign.rkt")
         (only-in "../foreign/structs.rkt"
                  booster-impl-log
                  set-booster-impl-cache!
                  set-booster-impl-log!)
         (only-in "booster.rkt" booster-boosted-rounds booster-kind booster-set-param!)
         "callback.rkt"
         (only-in "categories.rkt" matrix-coding model-coding uncoded)
         "dmatrix.rkt"
         "evaluation.rkt"
         "features.rkt"
         "input.rkt")

(provide boost!
         train
         booster-update-one-iter!
         booster-train-one-iter!
         booster-eval-one-iter)

(define (params->pairs params)
  (cond
    [(not params) '()]
    [(hash? params) (hash->list params)]
    [else params]))

;; Not checked for NaN: the objective may give what it likes.
(define (derivatives who what values)
  (row-values->f32vector (subject who what '()) values #f 'any))

(define (maybe-param key value)
  (if value (list (cons key value)) '()))

(define (metric-params metrics)
  (if (list? metrics)
      (for/list ([metric (in-list metrics)]) (cons 'eval_metric metric))
      (maybe-param 'eval_metric metrics)))

;; A table is read as the training data was.
(define (evaluation-set s data dtrain labels weights columns missing unseen-category)
  (cond
    [(foreign:dmatrix? data) data]
    [else
     (check-names s (matrix-names dtrain) (feature-names data columns (used-columns labels weights)))
     (dmatrix data
              #:labels labels
              #:weights weights
              #:columns columns
              #:missing missing
              #:unseen-category unseen-category
              #:features (matrix-coding dtrain)
              #:subject s)]))

(define (evals-subject who name)
  (subject who (if (eq? who 'train) "#:evals" "evals") (list "evaluation set" name)))

;; -> a new booster with the model `from`, the argument #:from.
(define (start-from from)
  (define b (foreign:booster-create))
  (define (load!)
    (cond
      [(foreign:booster? from)
       (foreign:booster-unserialize-from-bytes! b (foreign:booster-serialize-to-bytes from))]
      [(bytes? from) (foreign:booster-load-model-from-bytes! b from)]
      [else (foreign:booster-load-model! b (path->complete-path from))]))
  ;; XGBoost puts the place in its source before a problem, and a stack trace after
  ;; it. A message without them is C++'s, as "std::bad_alloc", about a length read
  ;; from what is no model.
  (define (reason message)
    (match message
      [(pregexp #px"(?s:\\[[0-9:]+\\] \\S+:[0-9]+: (.*?)\\s*(?:\nStack trace:.*)?$)" (list _ problem))
       problem]
      [_ #:when (bytes? from) "the bytes are not a model"]
      [_ #:when (path-string? from) "the file is not a model"]
      [_ message]))
  (define (refuse-start e)
    (raise-arguments-error 'train
                           "#:from is not a model that training can continue"
                           "from" from
                           "reason" (~> e exn-message reason unquoted-printing-string)))
  (with-handlers ([exn:fail? refuse-start])
    (load!))
  b)

;; What the model that training continues says of the features of raw data.
(define (features-to-continue s model X labels weights columns)
  (when (named-data? X)
    (check-names s (model-names model) (feature-names X columns (used-columns labels weights))))
  (model-coding 'train model))

;; XGBoost makes a booster of another kind anew, without the rounds that it has.
(define (call-keeping-rounds b set-params!)
  (define rounds (booster-boosted-rounds b))
  (define kind (booster-kind b #:who 'train))
  (set-params!)
  (define new-kind (booster-kind b #:who 'train))
  (unless (or (zero? rounds) (equal? new-kind kind))
    (raise-arguments-error 'train
                           "#:from has rounds of another kind of booster, which would be dropped"
                           "booster of #:from" kind
                           "booster of the parameters" new-kind
                           "rounds of #:from" rounds)))

;; Without `scores`, a round has none. The model that training continues, `from`, is
;; the caller's, and is not given the log even if a hook returns it.
(define (boost! model rounds callbacks #:update! update! #:scores scores #:from [from #f])
  (define (stops? hook round newest)
    (for/fold ([stop? #f]) ([callback (in-list callbacks)])
      (or (eq? ((hook callback) model round newest) #t) stop?)))
  (define (score! round)
    (define newest (scores round))
    (set-booster-impl-log! model (cons newest (booster-impl-log model)))
    newest)
  (for ([callback (in-list callbacks)])
    ((training-callback-before-training callback) model))
  (let loop ([round 0] [newest '()])
    (unless (or (= round rounds)
                (stops? training-callback-before-iteration round newest))
      (update! round)
      (define scored (if scores (score! round) '()))
      (unless (stops? training-callback-after-iteration round scored)
        (loop (add1 round) scored))))
  (define log (booster-impl-log model))
  (for/fold ([model model]) ([callback (in-list callbacks)])
    (match ((training-callback-after-training callback) model)
      [(? foreign:booster? replacement)
       (unless (or (eq? replacement from) (pair? (booster-impl-log replacement)))
         (set-booster-impl-log! replacement log))
       replacement]
      [_ model])))

(define (train X
               #:labels [labels #f]
               #:weights [weights #f]
               #:columns [columns #f]
               #:ncol [ncol #f]
               #:missing [missing +nan.0]
               #:categorical [categorical #f]
               #:unseen-category [unseen-category 'error]
               #:params [params '()]
               #:rounds [rounds 10]
               #:evals [evals '()]
               #:early-stopping-rounds [early-stopping-rounds #f]
               #:maximize? [maximize? 'auto]
               #:verbose-eval [verbose-eval #t]
               #:objective [objective #f]
               #:objective-fn [objective-fn #f]
               #:metric-fn [metric-fn #f]
               #:callbacks [own-callbacks '()]
               #:from [from #f]
               #:eta [eta #f]
               #:max-depth [max-depth #f]
               #:num-class [num-class #f]
               #:eval-metric [eval-metric #f]
               #:verbosity [verbosity #f])
  (define s (subject 'train "X" '()))
  (define start (and from (start-from from)))
  (define dtrain
    (if (foreign:dmatrix? X)
        X
        (dmatrix X
                 #:labels labels
                 #:weights weights
                 #:columns columns
                 #:ncol ncol
                 #:missing missing
                 #:categorical categorical
                 #:unseen-category unseen-category
                 #:features (if start
                                (features-to-continue s start X labels weights columns)
                                uncoded)
                 #:subject s)))
  (match-define (list (cons eval-names eval-data) ...) evals) ;; noqa
  (define eval-subjects
    (for/list ([name (in-list eval-names)])
      (evals-subject 'train name)))
  (define eval-sets
    (for/list ([set-subject (in-list eval-subjects)]
               [data (in-list eval-data)])
      (evaluation-set set-subject data dtrain labels weights columns missing unseen-category)))
  (define used (cons dtrain eval-sets))
  (define b (or start (foreign:booster-create used)))
  ;; XGBoost forgets the DMatrices of a booster that it loads a model into.
  (when start
    (set-booster-impl-cache! b used))
  (define features (matrix-coding dtrain))
  (define (adopt-all!)
    (adopt-features! s b dtrain)
    (for ([set-subject (in-list eval-subjects)]
          [dm (in-list eval-sets)])
      (check-evaluation-set set-subject features b dm)))
  (adopt-all!)
  ;; An evaluation set may have named the model after unnamed data was let through.
  (when (positive? rounds)
    (adopt-all!))
  (when from
    (check-width s (foreign:booster-num-feature b) (foreign:dmatrix-cols dtrain)))
  (for ([set-subject (in-list eval-subjects)]
        [dm (in-list eval-sets)])
    (check-width set-subject (foreign:dmatrix-cols dtrain) (foreign:dmatrix-cols dm)
                 #:narrower? #t))
  (define all-params
    (append (params->pairs params)
            (maybe-param 'objective objective)
            (maybe-param 'eta eta)
            (maybe-param 'max_depth max-depth)
            (maybe-param 'num_class num-class)
            (metric-params eval-metric)
            (maybe-param 'verbosity verbosity)))
  (define (set-params!)
    (for ([param (in-list all-params)])
      (match-define (cons key value) param)
      (booster-set-param! b key value)))
  (if from
      (call-keeping-rounds b set-params!)
      (set-params!))
  (define (update! round)
    (cond
      [objective-fn
       (define-values (preds _shape)
         (foreign:booster-predict b dtrain #:output 'margin #:training? #t))
       (define-values (gradient hessian) (objective-fn preds dtrain))
       (foreign:booster-train-one-iter! b round dtrain
                                        (derivatives 'train "the gradient" gradient)
                                        (derivatives 'train "the Hessian" hessian))]
      [else (foreign:booster-update-one-iter! b round dtrain)]))
  (define named-sets (map cons eval-names eval-sets))
  (define output (if objective-fn 'margin 'value))
  (define (own-scores)
    (for/list ([(name dm) (in-dict named-sets)])
      (define-values (preds _shape) (foreign:booster-predict b dm #:output output))
      (cons name (metric-fn-scores metric-fn preds dm))))
  (define first-scores #f)
  (define (scores round)
    (define built-in (parse-scores (foreign:booster-eval-one-iter b round named-sets) eval-names))
    (define all (if metric-fn (add-scores built-in (own-scores)) built-in))
    (when (and early-stopping-rounds (null? all))
      (raise-arguments-error 'train
                             "#:early-stopping-rounds has no metric to go by"
                             "rounds" early-stopping-rounds))
    (if first-scores
        (check-same-metrics round first-scores all)
        (set! first-scores all))
    all)
  (define evaluates? (pair? evals))
  (define callbacks
    (append own-callbacks
            (built-in-callbacks #:verbose-eval (and evaluates? verbose-eval)
                                #:early-stopping-rounds early-stopping-rounds
                                #:maximize? maximize?)))
  (boost! b rounds callbacks
          #:update! update!
          #:scores (and evaluates? scores)
          #:from from))

(define (booster-update-one-iter! b iter dtrain)
  (adopt-features! (subject 'booster-update-one-iter! "dtrain" '()) b dtrain)
  (foreign:booster-update-one-iter! b iter dtrain))

(define (booster-train-one-iter! b iter dtrain gradient hessian)
  (define who 'booster-train-one-iter!)
  (adopt-features! (subject who "dtrain" '()) b dtrain)
  (foreign:booster-train-one-iter! b iter dtrain
                                   (derivatives who "gradient" gradient)
                                   (derivatives who "hessian" hessian)))

(define (booster-eval-one-iter b iter evals)
  (define who 'booster-eval-one-iter)
  (for ([entry (in-list evals)])
    (match-define (cons name dm) entry)
    (check-evaluation-set (evals-subject who name) (trained-coding who b) b dm))
  (foreign:booster-eval-one-iter b iter evals))
