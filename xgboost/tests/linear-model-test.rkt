#lang racket/base

;; Models of gblinear, which have coefficients in the place of trees, and none before the first
;; round.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in json bytes->jsexpr jsexpr->bytes)
           (only-in racket/match match-define)
           rackunit
           (prefix-in foreign: "../foreign.rkt")
           "../main.rkt"
           "refusal.rkt")

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 5.0) (7.0 9.0)))
  (define data (dmatrix rows #:labels '(1.0 2.0 4.0 5.0)))
  (define linear '((booster . "gblinear") (updater . "coord_descent") (verbosity . 0)))

  (define (fit #:rounds rounds . params)
    (train data #:rounds rounds #:params (append params linear)))

  (define (dumps b)
    (for*/list ([format (in-list '("text" "json" "dot"))]
                [names (in-list '(#f ("a" "b")))])
      (booster-dump b
                    #:format format
                    #:feature-names names
                    #:feature-types (and names '("q" "q")))))

  ;; Copies of `b`, and `b`.
  (define (copies b)
    (define loaded (booster))
    (foreign:booster-load-model-from-bytes! loaded (booster->model-bytes b))
    (define reset (bytes->booster (booster->bytes b)))
    (booster-reset! reset)
    (list (bytes->booster (booster->bytes b))
          (model-bytes->booster (booster->model-bytes b #:format "json"))
          loaded
          reset
          b))

  (test-case "without rounds, a linear model has an empty dump and no scores, as one of trees"
    (check-equal? (booster-dump (train data #:rounds 0 #:params '((verbosity . 0)))) '())
    (for ([b (in-list (copies (fit #:rounds 0)))])
      (check-equal? (dumps b) (for/list ([_ (in-range 6)]) '()))
      (check-equal? (foreign:booster-dump-model b) '())
      (for ([type (in-list '("weight" "gain"))])
        (refused read booster-feature-score
                 ("a linear model has no coefficients before its first round")
                 (booster-feature-score b #:importance-type type)))
      (check-equal? (booster-boosted-rounds b) 0)
      (booster-update-one-iter! b 0 data)
      (check-equal? (length (booster-dump b)) 1)))

  (define (scores b)
    (f32vector->list (hash-ref (booster-feature-score b) 'scores)))

  (test-case "a prediction gives zeros"
    (define b (fit #:rounds 0))
    (predict b data)
    (check-equal? (booster-dump b) '("bias:\n0\nweight:\n0\n0\n"))
    (check-equal? (scores b) '(0.0 0.0)))

  (test-case "a file that does not say how many rounds it has keeps its coefficients"
    (define b (fit #:rounds 2))
    (define model (bytes->jsexpr (booster->model-bytes b #:format "json")))
    (match-define (hash* ['learner (and learner (hash* ['gradient_booster booster]))]) model)
    (match-define (hash* ['model coefficients]) booster)
    (define old-booster
      (hash-set booster 'model (hash-remove coefficients 'boosted_rounds)))
    (define old
      (model-bytes->booster
       (jsexpr->bytes
        (hash-set model 'learner (hash-set learner 'gradient_booster old-booster)))))
    (check-equal? (booster-boosted-rounds old) 0)
    (check-equal? (booster-dump old) (booster-dump b))
    (check-equal? (booster-dump old #:format "json") (booster-dump b #:format "json"))
    (check-equal? (scores old) (scores b))
    (check-equal? (predict old rows) (predict b rows)))

  ;; XGBoost would read past the end of them.
  (test-case "coefficients keep the number of outputs, also without rounds"
    (define outputs "the parameters give another number of outputs than the model has")
    (define b (fit #:rounds 0))
    (predict b data)
    (for ([param (in-list '((num_target . 3) (num_class . 3)))])
      (refused read booster-set-param! (outputs) (booster-set-param! b (car param) (cdr param))))
    (booster-set-param! b 'num_target 1)
    (check-equal? (predict b data) (predict (fit #:rounds 0) data))
    (booster-set-param! b 'booster "gbtree")
    (check-equal? (booster-dump b) '())
    (define unused (fit #:rounds 0))
    (booster-set-param! unused 'num_target 3)
    (check-equal? (map length (predict unused data)) '(3 3 3 3))))
