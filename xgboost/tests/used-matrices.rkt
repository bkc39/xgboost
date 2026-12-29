#lang racket/base

;; Boosters of every kind, and the uses of a DMatrix whose results depend on the
;; predictions that a booster keeps for it.

(require (only-in ffi/vector f32vector f32vector->list f32vector-length list->f32vector
                  make-f32vector)
         rackunit
         "../foreign.rkt"
         (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
         (only-in "fixtures.rkt" prediction-as)
         (only-in "trained-boosters.rkt" regression-features regression-labels train-booster))

(provide absolute-error
         check-as-fresh
         copy-of
         evaluation
         first-use!
         kinds
         margin
         matrix
         native-calls
         outputs
         parts
         prediction
         quantile-error
         step-with-gradients!
         train-kind
         tree-kinds
         update!)

(define three-classes '(("objective" . "multi:softprob") ("num_class" . "3")))

(define kinds
  (hash "gbtree" '()
        "exact" '(("tree_method" . "exact"))
        "approx" '(("tree_method" . "approx"))
        "2 trees a round" '(("num_parallel_tree" . "2"))
        "3 classes" three-classes
        "multi-output trees" `(("multi_strategy" . "multi_output_tree") ,@three-classes)
        ;; Two boosters drop the same trees in the same round.
        "dart" '(("booster" . "dart") ("rate_drop" . "0.5") ("one_drop" . "1")
                                      ("seed_per_iteration" . "1"))
        ;; Its default updater races between threads.
        "gblinear" '(("booster" . "gblinear") ("updater" . "coord_descent"))))

(define (outputs params)
  (if (assoc "num_class" params) 3 1))

(define (labels params)
  (if (assoc "num_class" params)
      (f32vector 0.0 1.0 2.0 0.0 1.0 2.0 0.0 1.0)
      (regression-labels)))

;; Another number for each row, output and seed.
(define (margin n-outputs #:seed [seed 1])
  (list->f32vector (for/list ([i (in-range (* 8 n-outputs))])
                     (/ (exact->inexact (modulo (* (+ i seed) (+ i 3)) 11)) 4.0))))

(define (matrix params [base-margin #f])
  (define dm (dmatrix-create-from-mat (regression-features) 8 3))
  (dmatrix-set-float-info! dm "label" (labels params))
  (when base-margin
    (dmatrix-set-float-info! dm "base_margin" base-margin))
  dm)

(define (train-kind params #:rounds [rounds 4])
  (train-booster #:params params #:rounds rounds #:labels (labels params)))

(define (prediction b dm #:output [output 'value] #:range [range '(0 . 0)])
  (prediction-as f32vector->list
                 (booster-predict b dm #:output output #:iteration-range range)))

;; A booster without rounds has only the prediction for training.
(define (first-use! b dm)
  (define-values (_predictions _shape)
    (booster-predict b dm #:training? (zero? (booster-boosted-rounds b))))
  (void))

(define (evaluation b dm)
  (booster-eval-one-iter b 0 (list (cons "data" dm))))

(define (copy-of b)
  (define copy (booster-create))
  (booster-unserialize-from-bytes! copy (booster-serialize-to-bytes b))
  copy)

(define (update! b iter dm _params)
  (booster-update-one-iter! b iter dm))

(define (step-with-gradients! b iter dm params)
  (define grad (margin (outputs params) #:seed iter))
  (booster-train-one-iter! b iter dm grad (make-f32vector (f32vector-length grad) 1.0)))

(define-check (check-as-fresh b dm fresh)
  (for ([output (in-list '(value margin))])
    (check-equal? (prediction b dm #:output output) (prediction b fresh #:output output)))
  (check-equal? (evaluation b dm) (evaluation b fresh)))

(define (native-calls thunk)
  (define calls 0)
  (parameterize ([current-pointer-window-hook (lambda () (set! calls (add1 calls)))])
    (thunk))
  calls)

;; A gblinear booster refuses a part of its rounds.
(define tree-kinds
  (hash-remove kinds "gblinear"))

(define parts '((0 . 2) (1 . 3) (3 . 0)))

(define absolute-error '(("objective" . "reg:absoluteerror") ("base_score" . "0.5")))

(define quantile-error
  '(("objective" . "reg:quantileerror") ("quantile_alpha" . "0.3") ("base_score" . "0.5")))
