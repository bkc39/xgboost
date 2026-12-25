#lang racket/base

;; High-level training.
;;
;; `train` builds a booster, from another model if there is one, applies
;; parameters (from a hash/alist plus
;; convenience keywords), and runs `#:rounds` boosting iterations — either
;; the built-in objective or a Racket `#:objective-fn` supplying gradient and
;; Hessian — with callbacks around them.  The remaining procedures are thin
;; per-step training calls.

(require (only-in racket/dict in-dict)
         (only-in racket/match match match-define)
         (prefix-in foreign: "../foreign.rkt")
         (only-in "../foreign/structs.rkt" set-booster-impl-history!)
         (only-in "booster.rkt" booster-set-param!)
         "callback.rkt"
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

(define (evaluation-set s data labels weights columns missing)
  (if (foreign:dmatrix? data)
      data
      (dmatrix data
               #:labels labels
               #:weights weights
               #:columns columns
               #:missing missing
               #:subject s)))

(define (evals-subject who name)
  (subject who (if (eq? who 'train) "#:evals" "evals") (list "evaluation set" name)))

;; Loads the model `from` into `b`, with its parameters if it is a booster. A
;; file or model bytes have none.
(define (load-start! b from)
  (define (load!)
    (cond
      [(foreign:booster? from)
       (foreign:booster-unserialize-from-bytes! b (foreign:booster-serialize-to-bytes from))]
      [(bytes? from) (foreign:booster-load-model-from-bytes! b from)]
      [else (foreign:booster-load-model! b (path->complete-path from))]))
  ;; Without the place in XGBoost's source, and the stack trace.
  (define (reason message)
    (match message
      [(pregexp #px"(?s:\\[[0-9:]+\\] \\S+:[0-9]+: (.*?)\\s*(?:\nStack trace:.*)?$)" (list _ problem))
       problem]
      [_ message]))
  (define (refuse-start e)
    (raise-arguments-error 'train
                           "#:from is not a model that training can continue"
                           "from" from
                           "reason" (unquoted-printing-string (reason (exn-message e)))))
  (with-handlers ([exn:fail? refuse-start])
    (load!)))

(define (stops? hook callbacks model round log)
  (for/fold ([stop? #f]) ([callback (in-list callbacks)])
    (or (eq? ((hook callback) model round log) #t) stop?)))

(define (boost! model rounds callbacks #:update! update! #:scores scores)
  (for ([callback (in-list callbacks)])
    ((training-callback-before-training callback) model))
  (define log
    (let loop ([round 0] [log '()])
      (cond
        [(or (= round rounds)
             (stops? training-callback-before-iteration callbacks model round log))
         log]
        [else
         (update! round)
         (define scored (if scores (cons (scores round) log) log))
         (if (stops? training-callback-after-iteration callbacks model round scored)
             scored
             (loop (add1 round) scored))])))
  (define history (log->history log))
  (set-booster-impl-history! model history)
  (for/fold ([model model]) ([callback (in-list callbacks)])
    (define replacement ((training-callback-after-training callback) model))
    (cond
      [(foreign:booster? replacement)
       (set-booster-impl-history! replacement history)
       replacement]
      [else model])))

(define (train X
               #:labels [labels #f]
               #:weights [weights #f]
               #:columns [columns #f]
               #:ncol [ncol #f]
               #:missing [missing +nan.0]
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
  (define dtrain
    (if (foreign:dmatrix? X)
        X
        (dmatrix X
                 #:labels labels
                 #:weights weights
                 #:columns columns
                 #:ncol ncol
                 #:missing missing
                 #:subject s)))
  (match-define (list (cons eval-names eval-data) ...) evals) ;; noqa
  (define eval-subjects
    (for/list ([name (in-list eval-names)])
      (evals-subject 'train name)))
  (define eval-sets
    (for/list ([set-subject (in-list eval-subjects)]
               [data (in-list eval-data)])
      (evaluation-set set-subject data labels weights columns missing)))
  (define b (foreign:booster-create (cons dtrain eval-sets)))
  (when from
    (load-start! b from))
  (define (adopt-all!)
    (for ([matrix-subject (in-list (cons s eval-subjects))]
          [dm (in-list (cons dtrain eval-sets))])
      (adopt-features! matrix-subject b dm)))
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
  (for ([param (in-list all-params)])
    (match-define (cons key value) param)
    (booster-set-param! b key value))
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
  (boost! b rounds callbacks #:update! update! #:scores (and evaluates? scores)))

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
  (for ([entry (in-list evals)])
    (match-define (cons name dm) entry)
    (adopt-features! (evals-subject 'booster-eval-one-iter name) b dm))
  (foreign:booster-eval-one-iter b iter evals))
