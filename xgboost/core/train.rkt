#lang racket/base

;; High-level training.
;;
;; `train` builds a booster, applies parameters (from a hash/alist plus
;; convenience keywords), and runs `#:rounds` boosting iterations — either
;; the built-in objective or a Racket `#:objective-fn` supplying gradient and
;; Hessian.  The remaining procedures are thin per-step training calls.

(require (only-in racket/string string-replace)
         (prefix-in foreign: "../foreign.rkt")
         "dmatrix.rkt"
         "features.rkt"
         "input.rkt")

(provide train
         booster-set-param!
         booster-update-one-iter!
         booster-train-one-iter!
         booster-eval-one-iter)

(define (param-key->string k)
  (cond
    [(string? k) k]
    [(symbol? k) (string-replace (symbol->string k) "-" "_")]
    [(keyword? k) (string-replace (keyword->string k) "-" "_")]
    [else (format "~a" k)]))

(define (param-value->string v)
  (cond
    [(string? v) v]
    [(symbol? v) (symbol->string v)]
    [(keyword? v) (keyword->string v)]
    [(boolean? v) (if v "true" "false")]
    [(exact-integer? v) (number->string v)]
    [(real? v) (number->string (real->double-flonum v))]
    [else (format "~a" v)]))

(define (params->pairs params)
  (cond
    [(not params) '()]
    [(hash? params) (hash->list params)]
    [else params]))

;; Not checked for NaN: the objective may give what it likes.
(define (derivatives who what values)
  (define s (subject who what '()))
  (unless (sequence? values)
    (refuse s "is not a list, vector, f32vector, flvector or Polars series" "given" values))
  (row-values->f32vector s values #f 'any))

(define (maybe-param key value)
  (if value (list (cons key value)) '()))

(define (evaluation-set name data labels weights columns missing)
  (if (foreign:dmatrix? data)
      data
      (dmatrix data
               #:labels labels
               #:weights weights
               #:columns columns
               #:missing missing
               #:subject (evals-subject 'train name))))

(define (evals-subject who name)
  (subject who (if (eq? who 'train) "#:evals" "evals") (list "evaluation set" name)))

(define (train X
               #:labels [labels #f]
               #:weights [weights #f]
               #:columns [columns #f]
               #:ncol [ncol #f]
               #:missing [missing +nan.0]
               #:params [params '()]
               #:rounds [rounds 10]
               #:evals [evals '()]
               #:objective [objective #f]
               #:objective-fn [objective-fn #f]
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
  (define eval-names (map car evals))
  (define eval-sets
    (for/list ([entry (in-list evals)])
      (evaluation-set (car entry) (cdr entry) labels weights columns missing)))
  (define b (foreign:booster-create (cons dtrain eval-sets)))
  (define subjects
    (for/list ([name (in-list eval-names)])
      (evals-subject 'train name)))
  (define (adopt-all!)
    (adopt-features! s b dtrain)
    (for ([set-subject (in-list subjects)]
          [dm (in-list eval-sets)])
      (adopt-features! set-subject b dm)))
  (adopt-all!)
  ;; An evaluation set may have named the model after unnamed data was let through.
  (when (positive? rounds)
    (adopt-all!))
  (for ([set-subject (in-list subjects)]
        [dm (in-list eval-sets)])
    (check-width set-subject (foreign:dmatrix-cols dtrain) (foreign:dmatrix-cols dm)
                 #:narrower? #t))
  (define all-params
    (append (params->pairs params)
            (maybe-param 'objective objective)
            (maybe-param 'eta eta)
            (maybe-param 'max_depth max-depth)
            (maybe-param 'num_class num-class)
            (maybe-param 'eval_metric eval-metric)
            (maybe-param 'verbosity verbosity)))
  (for ([p (in-list all-params)])
    (foreign:booster-set-param! b
                                (param-key->string (car p))
                                (param-value->string (cdr p))))
  (cond
    [objective-fn
     (for ([iter (in-range rounds)])
       (define preds
         (foreign:booster-predict b dtrain #:output 'margin))
       (define-values (gradient hessian) (objective-fn preds dtrain))
       (foreign:booster-train-one-iter! b iter dtrain
                                        (derivatives 'train "the gradient" gradient)
                                        (derivatives 'train "the Hessian" hessian)))]
    [else
     (for ([iter (in-range rounds)])
       (foreign:booster-update-one-iter! b iter dtrain))])
  b)

(define (booster-set-param! b key value)
  (foreign:booster-set-param! b
                              (param-key->string key)
                              (param-value->string value)))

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
    (adopt-features! (evals-subject 'booster-eval-one-iter (car entry)) b (cdr entry)))
  (foreign:booster-eval-one-iter b iter evals))
