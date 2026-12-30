#lang racket/base

;; The places of the nodes of a tree.

(module+ test
  (require (only-in racket/list append-map group-by)
           (only-in racket/match match)
           rackunit
           "../plot/layout.rkt")

  (define gap 7)

  ;; A tree with at most `depth` splits above a leaf.
  (define (random-tree depth)
    (branch 'node
            (* 2 (add1 (random 50)))
            (if (or (zero? depth) (zero? (random 4)))
                '()
                (list (random-tree (sub1 depth)) (random-tree (sub1 depth))))))

  ;; From left to right in each rank.
  (define (nodes one)
    (cons one (append-map nodes (placed-children one))))

  (define (left one)
    (- (placed-center one) (/ (placed-size one) 2)))
  (define (right one)
    (+ (placed-center one) (/ (placed-size one) 2)))

  ;; The least distance between two trees in the ranks that both have.
  (define (between one other)
    (apply min
           (for*/list ([a (in-list (nodes one))]
                       [b (in-list (nodes other))]
                       #:when (= (placed-depth a) (placed-depth b)))
             (- (left b) (right a)))))

  (define (check-tree one)
    (match (placed-children one)
      ['() (void)]
      [(and children (list first second))
       (check-equal? (placed-center one) (/ (+ (placed-center first) (placed-center second)) 2))
       (check-equal? (map placed-depth children)
                     (list (add1 (placed-depth one)) (add1 (placed-depth one))))
       (check-not-false (memv (between first second) (list gap (add1 gap))))
       (for-each check-tree children)]))

  (test-case "the trees below a split are as near as they can be, and the split in the middle"
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed 102)
      (for ([i (in-range 200)])
        (define root (arrange (random-tree (modulo i 7)) gap))
        (check-equal? (list (placed-center root) (placed-depth root)) '(0 0))
        (check-tree root)
        (check-true (andmap (compose1 exact-integer? placed-center) (nodes root)))
        (for ([rank (in-list (group-by placed-depth (nodes root)))])
          (check-equal? rank (sort rank < #:key placed-center)))))))
