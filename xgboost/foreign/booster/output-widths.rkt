#lang racket/base

;; How many values each output has for a row, as a booster remembers it, so that a
;; prediction fits its buffer the first time.  Whatever may change the parameters
;; of the booster calls `forget-output-widths!`.

(require "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt")

(provide output-width
         learn-output-width!
         keep-output-width!
         forget-output-widths!)

(define (output-width b output)
  (hash-ref (booster-impl-widths b) output 1))

;; XGBoost tells the number of outputs only in its config.  A string in there has
;; its quotes escaped, so only the parameters match.  Values may be fewer, as with
;; multi:softmax, but not more.
(define (learn-output-width! who b output)
  (define (outputs)
    (define config
      (copy-string-result who
                          (lambda (capacity buf)
                            (xgb-booster-save-json-config/raw b capacity buf))))
    (apply max
           1
           (map string->number
                (regexp-match* #px"\"num_(?:class|target)\":\"(\\d+)\"" config
                               #:match-select cadr))))
  (hash-ref! (booster-impl-widths b) output outputs))

(define (keep-output-width! b output width)
  (hash-set! (booster-impl-widths b) output width))

(define (forget-output-widths! b)
  (hash-clear! (booster-impl-widths b)))
