#lang racket/base

;; How many values each output has for a row, as a booster remembers it, so that a
;; prediction fits its buffer the first time.  Whatever may change the parameters
;; of the booster calls `forget-output-widths!`.  Without rounds XGBoost may still
;; count the outputs again, from the labels of a DMatrix.

(require "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt")

(provide booster-save-json-config
         output-width
         config-outputs
         learn-output-width!
         keep-output-width!
         forget-output-widths!)

(define (output-width b output)
  (hash-ref (booster-impl-widths b) output 1))

(define (booster-save-json-config h #:who [who 'booster-save-json-config])
  (copy-string-result who
                      (lambda (capacity buf)
                        (xgb-booster-save-json-config/raw h capacity buf))))

;; XGBoost tells the number of outputs only in its config.  A string in there has
;; its quotes escaped, so only the parameters match.
(define (config-outputs config)
  (apply max
         1
         (map string->number
              (regexp-match* #px"\"num_(?:class|target)\":\"(\\d+)\"" config
                             #:match-select cadr))))

;; Values may be fewer than the outputs, as with multi:softmax, but not more.
(define (learn-output-width! who b output)
  (define (outputs)
    (config-outputs (booster-save-json-config b #:who who)))
  (hash-ref! (booster-impl-widths b) output outputs))

;; A row has as many leaves as the rounds of the prediction have trees.
(define (keep-output-width! b output width)
  (unless (eq? output 'leaf)
    (hash-set! (booster-impl-widths b) output width)))

(define (forget-output-widths! b)
  (hash-clear! (booster-impl-widths b)))
