#lang racket/base

(module+ test
  (require (only-in racket/list take)
           rackunit
           "../../main.rkt"
           "../19-booster-dumps-feature-scores.rkt")

  (check-equal? (sort (map car (take effects 2)) string<?) '("bmi" "ltg"))
  (check > (cdr (list-ref effects 1)) (* 3/2 (cdr (list-ref effects 2))))
  (for ([row (in-list shares)]
        [margin (in-list (predict model patients #:output 'margin))])
    (check-= (apply + row) margin 1e-2)))
