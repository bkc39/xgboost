#lang racket/base

;; High-level training.
;;
;; `train` builds a booster, from another model if there is one, applies
;; parameters (from a hash/alist plus convenience keywords), and runs `#:rounds`
;; boosting iterations — either the built-in objective or a Racket
;; `#:objective-fn` supplying gradient and Hessian — with callbacks around them.
;; The remaining procedures are thin per-step training calls.

(require (only-in racket/dict dict-keys dict-values in-dict)
         (only-in racket/match match match-define)
         (prefix-in foreign:
                    (except-in "../foreign.rkt"
                               booster-eval-one-iter
                               booster-reset!
                               booster-train-one-iter!
                               booster-update-one-iter!))
         (prefix-in foreign:
                    (only-in "../foreign/booster/core.rkt"
                             booster-reset!
                             booster-train-one-iter!
                             booster-update-one-iter!))
         (prefix-in foreign: (only-in "../foreign/booster/inspect.rkt" booster-eval-one-iter))
         (only-in "../foreign/structs.rkt"
                  booster-impl-best-round
                  booster-impl-log
                  dmatrix-impl-from-file?
                  set-booster-impl-best-round!
                  set-booster-impl-cache!
                  set-booster-impl-earlier-rounds!
                  set-booster-impl-log!)
         (only-in "booster.rkt"
                  booster-boosted-rounds
                  booster-num-feature
                  booster-set-params!
                  estimates-first-score?
                  params->pairs)
         "callback.rkt"
         (only-in "categories.rkt" matrix-coding model-coding uncoded)
         "dmatrix.rkt"
         (only-in "estimator-attribute.rkt" check-raw-data)
         "evaluation.rkt"
         "features.rkt"
         "input.rkt"
         (only-in "persist.rkt" read-booster)
         (only-in "query-limits.rkt"
                  check-evaluation-bins
                  check-known-bins
                  check-label-width
                  check-labels
                  check-quantile-use
                  check-queries
                  check-query-weights
                  check-ruinous-params
                  check-scored-labels
                  labeled?
                  note-margins!
                  score-checked
                  train-checked!)
         (only-in "row-values.rkt" row-values->f32vector))

(provide as-dmatrix
         boost!
         evals-subject
         log-scores!
         round-procedures
         run-rounds!
         train
         training-params
         booster-update-one-iter!
         booster-train-one-iter!
         booster-eval-one-iter)

;; Not checked for NaN: the objective may give what it likes.
(define (derivatives who what values)
  (row-values->f32vector (subject who what '()) values #f 'any))

(define (maybe-param key value)
  (if value (list (cons key value)) '()))

(define (metric-params metrics)
  (if (list? metrics)
      (for/list ([metric (in-list metrics)]) (cons 'eval_metric metric))
      (maybe-param 'eval_metric metrics)))

(define (training-params params
                         #:objective objective
                         #:eta eta
                         #:max-depth max-depth
                         #:num-class num-class
                         #:eval-metric eval-metric
                         #:verbosity verbosity)
  (append (params->pairs params)
          (maybe-param 'objective objective)
          (maybe-param 'eta eta)
          (maybe-param 'max_depth max-depth)
          (maybe-param 'num_class num-class)
          (metric-params eval-metric)
          (maybe-param 'verbosity verbosity)))

(define (as-dmatrix s data
                    #:labels labels
                    #:weights weights
                    #:columns columns
                    #:ncol [ncol #f]
                    #:missing missing
                    #:categorical [categorical #f]
                    #:unseen-category unseen-category
                    #:features [features uncoded])
  (if (foreign:dmatrix? data)
      data
      (dmatrix data
               #:labels labels
               #:weights weights
               #:columns columns
               #:ncol ncol
               #:missing missing
               #:categorical categorical
               #:unseen-category unseen-category
               #:features features
               #:subject s)))

;; A table is read as the training data was.
(define (evaluation-set s data dtrain
                        #:labels labels
                        #:weights weights
                        #:columns columns
                        #:missing missing
                        #:unseen-category unseen-category)
  (unless (foreign:dmatrix? data)
    (check-names s (matrix-names dtrain)
                 (feature-names data columns (used-columns #:labels labels weights))))
  (as-dmatrix s data
              #:labels labels
              #:weights weights
              #:columns columns
              #:missing missing
              #:unseen-category unseen-category
              #:features (matrix-coding dtrain)))

;; A text file does not tell that its last features are missing in every row.
(define (check-evaluation-width s features dm)
  (check-width s features (foreign:dmatrix-cols dm)
               #:narrower? (or (dmatrix-impl-from-file? dm) (zero? (foreign:dmatrix-rows dm)))))

(define (evals-subject who name)
  (define what
    (case who
      [(train) "#:evals"]
      [(booster-eval-one-iter) "evals"]
      [(cv) "X"]
      [else "#:eval-set"]))
  (subject who what (list "evaluation set" name)))

;; What the model that training continues says of the features of raw data.
(define (features-to-continue s model X labels weights columns missing)
  (check-raw-data 'train model missing)
  (when (named-data? X)
    (check-names s (model-names model)
                 (feature-names X columns (used-columns #:labels labels weights))))
  (model-coding 'train model))

;; Does not call the hooks after the training. -> #t if a hook stopped it after a round,
;; not before one.
(define (run-rounds! model rounds callbacks #:update! update! #:scores scores)
  (define (stops? hook round newest)
    (for/fold ([stop? #f]) ([callback (in-list callbacks)])
      (or (eq? ((hook callback) model round newest) #t) stop?)))
  (for ([callback (in-list callbacks)])
    ((training-callback-before-training callback) model))
  (let loop ([round 0] [newest '()])
    (cond
      [(or (= round rounds) (stops? training-callback-before-iteration round newest)) #f]
      [else
       (update! round)
       (define scored (if scores (scores round) '()))
       (or (stops? training-callback-after-iteration round scored)
           (loop (add1 round) scored))])))

(define (log-scores! b scores)
  (set-booster-impl-log! b (cons scores (booster-impl-log b))))

;; The model that training continues, `from`, is the caller's, and is not given the
;; log even if a hook returns it.
(define (boost! model rounds callbacks #:update! update! #:scores scores #:from [from #f])
  (define (score! round)
    (define newest (scores round))
    (log-scores! model newest)
    newest)
  (define earlier-rounds (booster-boosted-rounds model #:who 'train))
  (set-booster-impl-earlier-rounds! model earlier-rounds)
  (run-rounds! model rounds callbacks #:update! update! #:scores (and scores score!))
  (define log (booster-impl-log model))
  (for/fold ([model model]) ([callback (in-list callbacks)])
    (match ((training-callback-after-training callback) model)
      [(? foreign:booster? replacement)
       (unless (or (eq? replacement from) (pair? (booster-impl-log replacement)))
         (set-booster-impl-log! replacement log)
         (set-booster-impl-best-round! replacement (booster-impl-best-round model))
         (set-booster-impl-earlier-rounds! replacement earlier-rounds))
       replacement]
      [_ model])))

(define (update-checked! who b iter dtrain)
  (define (train! after!)
    (foreign:booster-update-one-iter! b iter dtrain #:who who #:after after!))
  (train-checked! who b iter dtrain train!))

(define (eval-checked who b iter named-sets)
  (define (score! after!)
    (foreign:booster-eval-one-iter b iter named-sets #:who who #:after after!))
  (score-checked who b (map cdr named-sets) score!))

(define (round-procedures who b dtrain named-sets
                          #:objective-fn objective-fn
                          #:metric-fn metric-fn
                          #:early-stopping-rounds early-stopping-rounds
                          #:own-bins? [own-bins? #f])
  (define (update! round)
    (when (and (zero? round) (not objective-fn))
      (check-labels who b dtrain))
    (check-quantile-use who b dtrain #:own-bins? own-bins?)
    (when (zero? round)
      (for ([(name dm) (in-dict named-sets)])
        (check-evaluation-bins who name dtrain dm)))
    (cond
      [objective-fn
       (check-queries who b dtrain #:own-objective? #t)
       (define-values (preds _shape)
         (foreign:booster-predict b dtrain #:output 'margin #:training? #t))
       (define-values (gradient hessian) (objective-fn preds dtrain))
       (foreign:booster-train-one-iter! b round dtrain
                                        (derivatives who "the gradient" gradient)
                                        (derivatives who "the Hessian" hessian)
                                        #:who who)]
      [else (update-checked! who b round dtrain)]))
  (define output (if objective-fn 'margin 'value))
  (define (own-scores)
    (for/list ([(name dm) (in-dict named-sets)])
      (define-values (preds _shape) (foreign:booster-predict b dm #:output output))
      (cons name (metric-fn-scores metric-fn preds dm))))
  (define names (dict-keys named-sets))
  (define first-scores #f)
  (define (scores round)
    (for ([(name dm) (in-dict named-sets)])
      (check-scored-labels (evals-subject who name) b dm)
      (check-known-bins who b dm "evaluation set" name))
    (define built-in (parse-scores (eval-checked who b round named-sets) names))
    (define all (if metric-fn (add-scores who built-in (own-scores)) built-in))
    (when (and early-stopping-rounds (null? all))
      (raise-arguments-error who
                             "#:early-stopping-rounds has no metric to go by"
                             "rounds" early-stopping-rounds))
    (if first-scores
        (check-same-metrics who round first-scores all)
        (set! first-scores all))
    all)
  (values update! scores))

;; own-bins?: whether the caller made the bins of X, if it has any, for these parameters.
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
               #:verbosity [verbosity #f]
               #:own-bins? [own-bins? #f]
               #:who [who 'train])
  (define s (subject who "X" '()))
  (define start
    (and from
         (read-booster 'train "#:from is not a model that training can continue" "from" from)))
  (define dtrain
    (as-dmatrix s X
                #:labels labels
                #:weights weights
                #:columns columns
                #:ncol ncol
                #:missing missing
                #:categorical categorical
                #:unseen-category unseen-category
                #:features (if (and start (not (foreign:dmatrix? X)))
                               (features-to-continue s start X labels weights columns missing)
                               uncoded)))
  (match-define (list (cons eval-names eval-data) ...) evals) ;; noqa
  (define eval-subjects
    (for/list ([name (in-list eval-names)])
      (evals-subject who name)))
  (define eval-sets
    (for/list ([set-subject (in-list eval-subjects)]
               [data (in-list eval-data)])
      (evaluation-set set-subject data dtrain
                      #:labels labels
                      #:weights weights
                      #:columns columns
                      #:missing missing
                      #:unseen-category unseen-category)))
  (define used (cons dtrain eval-sets))
  (define b (or start (foreign:booster-create used)))
  ;; XGBoost forgets the DMatrices of a booster that it loads a model into.
  (when start
    (set-booster-impl-cache! b used))
  (define features (matrix-coding dtrain))
  (define (adopt-all!)
    (adopt-features! s b dtrain #:new? (not start))
    (for ([set-subject (in-list eval-subjects)]
          [dm (in-list eval-sets)])
      (check-evaluation-set set-subject features b dm)))
  (adopt-all!)
  ;; An evaluation set may have named the model after unnamed data was let through.
  (when (positive? rounds)
    (adopt-all!))
  (when from
    (define features-of-from (booster-num-feature b #:who who))
    ;; A model that is not trained has none.
    (unless (zero? features-of-from)
      (check-width s features-of-from (foreign:dmatrix-cols dtrain))
      (check-label-width (subject who "#:labels" '()) b dtrain)))
  (for ([set-subject (in-list eval-subjects)]
        [dm (in-list eval-sets)])
    (check-evaluation-width set-subject (foreign:dmatrix-cols dtrain) dm))
  (define pairs
    (training-params params
                     #:objective objective
                     #:eta eta
                     #:max-depth max-depth
                     #:num-class num-class
                     #:eval-metric eval-metric
                     #:verbosity verbosity))
  (note-margins! b dtrain)
  (booster-set-params! b pairs #:who who)
  (define-values (update! scores)
    (round-procedures who b dtrain (map cons eval-names eval-sets)
                      #:objective-fn objective-fn
                      #:metric-fn metric-fn
                      #:early-stopping-rounds early-stopping-rounds
                      #:own-bins? own-bins?))
  (define evaluates? (pair? evals))
  (define callbacks
    (append own-callbacks
            (built-in-callbacks #:verbose-eval (and evaluates? verbose-eval)
                                #:early-stopping-rounds early-stopping-rounds
                                #:maximize? maximize?)))
  (define trained
    (boost! b rounds callbacks
            #:update! update!
            #:scores (and evaluates? scores)
            #:from from))
  ;; Without a round the model is its first score, which a reset takes from the labels.
  (when (and (eq? trained b)
             (not start)
             (zero? (booster-num-feature b #:who who))
             (labeled? dtrain))
    (check-query-weights who b dtrain
                         #:own-objective? (and objective-fn
                                               (not (estimates-first-score? b #:who who))))
    (check-ruinous-params who b dtrain)
    (foreign:booster-reset! b #:who who))
  trained)

(define (booster-update-one-iter! b iter dtrain)
  (define who 'booster-update-one-iter!)
  (adopt-features! (subject who "dtrain" '()) b dtrain)
  (check-labels who b dtrain)
  (check-quantile-use who b dtrain)
  (update-checked! who b iter dtrain))

(define (booster-train-one-iter! b iter dtrain gradient hessian)
  (define who 'booster-train-one-iter!)
  (adopt-features! (subject who "dtrain" '()) b dtrain)
  (check-quantile-use who b dtrain)
  (check-queries who b dtrain #:own-objective? #t)
  (foreign:booster-train-one-iter! b iter dtrain
                                   (derivatives who "gradient" gradient)
                                   (derivatives who "hessian" hessian)))

(define (booster-eval-one-iter b iter evals)
  (define who 'booster-eval-one-iter)
  (for ([entry (in-list evals)])
    (match-define (cons name dm) entry)
    (define s (evals-subject who name))
    (check-evaluation-set s (trained-coding who b) b dm)
    (check-evaluation-width s (booster-num-feature b #:who who) dm)
    (check-scored-labels s b dm)
    (check-known-bins who b dm "evaluation set" name))
  (eval-checked who b iter evals))
