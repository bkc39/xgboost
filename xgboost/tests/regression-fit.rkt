#lang racket/base

;; test-runtime first: it pins OpenMP before the FFI loads.
(require "../private/test-runtime.rkt" ;; noqa
         (only-in racket/dict dict-ref dict-set in-dict)
         rackunit
         (only-in threading ~>)
         (only-in "../main.rkt" booster->model-bytes booster-eval-history predict train)
         "python-fixture.rkt")

(provide check-same-model
         deval
         dtrain
         evals
         fit
         map-scores
         params
         predictions
         scores-of)

(define regression (read-fixture "regression"))
(define evals (fixture->evals regression))
(define dtrain (dict-ref evals "train"))
(define deval (dict-ref evals "eval"))
(define params (dict-set (fixture-params regression) 'verbosity 0))

;; `train` on the regression data, unless the keywords say otherwise.
(define fit
  (make-keyword-procedure
   (lambda (kws args)
     (define defaults (hash '#:evals evals '#:params params '#:verbose-eval #f))
     (define given (for/fold ([all defaults]) ([kw (in-list kws)] [arg (in-list args)])
                     (hash-set all kw arg)))
     (define ordered (sort (hash-keys given) keyword<?))
     (keyword-apply train ordered (map (lambda (kw) (hash-ref given kw)) ordered)
                    (list dtrain)))))

(define (scores-of model set metric)
  (~> model booster-eval-history (dict-ref set) (dict-ref metric)))

(define (map-scores proc history)
  (for/list ([(set metrics) (in-dict history)])
    (cons set
          (for/list ([(metric scores) (in-dict metrics)])
            (cons metric (proc scores))))))

(define (predictions model dm)
  (predict model dm #:as 'f32vector))

(define (check-same-model a b)
  (check-equal? (booster->model-bytes a) (booster->model-bytes b)))
