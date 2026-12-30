#lang racket/base

;; The contracts of what selects a prediction: its output, rounds and base margin.

(require (only-in racket/contract/base and/c or/c)
         (only-in racket/format ~a)
         (only-in racket/match match-lambda)
         (only-in "../foreign/structs.rkt" booster?)
         (only-in "booster.rkt"
                  booster-best-iteration
                  booster-boosted-rounds
                  booster-num-feature
                  booster-outputs
                  gblinear?
                  multi-output-trees?)
         (only-in "input-contracts.rkt"
                  column-problem
                  explained
                  margin-rows-problem
                  row-values-problem
                  source-names
                  source-rows)
         (only-in "input.rkt" column-name? numbers-length numbers? rows?))

(provide fitted-problem
         fitted/c
         inplace-output/c
         iteration-range/c
         prediction-margin/c
         prediction-output/c)

;; XGBoost gives a model its features when it has the first score.
(define (fitted-problem who b)
  (and (zero? (booster-num-feature b #:who who)) "the model is not trained"))

(define (fitted/c who)
  (and/c booster? (explained 'fitted/c (lambda (b) (fitted-problem who b)))))

(define shap-outputs '(contribs approx-contribs interactions))
(define inplace-output/c (or/c 'value 'margin))
(define output/c
  (or/c 'value 'margin 'contribs 'approx-contribs 'interactions 'leaf))

(define (prediction-output/c who b)
  (define (output-problem output)
    (and (eq? output 'approx-contribs)
         (multi-output-trees? b #:who who)
         (string-append "the model has trees that give several outputs each "
                        "(multi_strategy is multi_output_tree), "
                        "and XGBoost has no approximate contributions of such trees")))
  (and/c output/c (explained 'output/c output-problem)))

(define (outputs-problem v rows outputs)
  (define n (if (column-name? v) rows (numbers-length v)))
  (define needed (* rows outputs))
  (define model-outputs (~a outputs (if (= outputs 1) " output" " outputs")))
  (cond
    [(rows? v) (margin-rows-problem v rows outputs (~a "the model has " model-outputs))]
    [(= n needed) #f]
    [else (~a n " values for " rows " rows of " model-outputs ", which need " needed)]))

;; The number of outputs is asked for last: it takes the model's whole configuration.
(define (prediction-margin/c who b src)
  (define (margin-problem v)
    (cond
      [(not v) #f]
      [(and (column-name? v) (column-problem (source-names src) v))]
      [(not (or (column-name? v) (numbers? v))) (row-values-problem src v)]
      [(source-rows src) => (lambda (rows) (outputs-problem v rows (booster-outputs b #:who who)))]
      [else #f]))
  (explained 'base-margin/c margin-problem))

(define (range-problem who b output begin end)
  (define rounds (booster-boosted-rounds b #:who who))
  (define last (if (zero? end) rounds end))
  (cond
    [(or (>= begin rounds) (> last rounds))
     (~a "the model has " rounds (if (= rounds 1) " round" " rounds"))]
    [(>= begin last) (~a "the range has no rounds; the model has " rounds)]
    [(and (positive? begin) (memq output rounds-from-0))
     (~a "#:output '" output " needs a range that begins at 0; "
         "for later rounds, use booster-slice")]
    [(and (< (- last begin) rounds) (gblinear? b #:who who))
     (~a "a gblinear model has only its last round, " (sub1 rounds)
         "; without #:iteration-range it predicts with that")]
    [else #f]))

(define rounds-from-0 (cons 'leaf shap-outputs))

(define (iteration-range/c who b output)
  (explained '(or/c (cons/c exact-nonnegative-integer? exact-nonnegative-integer?) 'best)
             (match-lambda
               ['(0 . 0) #f]
               [(cons (? exact-nonnegative-integer? begin) (? exact-nonnegative-integer? end))
                (range-problem who b output begin end)]
               ['best
                (define best (booster-best-iteration b #:who who))
                (if best
                    (range-problem who b output 0 (add1 best))
                    "the model was not trained with early stopping, so it has no best round")]
               [_ "expected a pair of the first round and the one after the last, or 'best"])))
