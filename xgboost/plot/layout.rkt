#lang racket/base

;; Places the nodes of a binary tree, across the ranks of its depths: neighbours in a rank are
;; `gap` apart or more, and a node is in the middle above its children.

(require (only-in racket/match match match* match-define)
         (only-in racket/math exact-ceiling))

(provide (struct-out branch)
         (struct-out placed)
         arrange)

;; children: none or two of the same.
(struct branch (item size children))

;; center: across the ranks, that of the root is 0. All are whole if the sizes are even.
(struct placed (item size center depth children))

;; An outline is the most left, or right, edge of a tree in each of its ranks. Each edge is
;; relative to the one above, and the first to the center of the root, so that a tree and what
;; is below a rank move in constant time.
(struct block (item size lefts rights spread children))

(define (move outline distance)
  (cons (+ (car outline) distance) (cdr outline)))

;; How far apart the centers of two neighbours must be.
(define (distance rights lefts gap)
  (let loop ([rights rights] [lefts lefts] [between 0] [most 0])
    (match* (rights lefts)
      [((cons right rights) (cons left lefts))
       (define overlap (- (+ between right) left))
       (loop rights lefts overlap (max most overlap))]
      [(_ _) (+ most gap)])))

;; The outline `near`, and that of `far` in the ranks below it.
(define (extend near far)
  (let loop ([near near] [far far] [between 0])
    (match* (near far)
      [(_ '()) near]
      [('() (cons edge below)) (cons (+ between edge) below)]
      [((cons own near) (cons edge far)) (cons own (loop near far (+ between (- edge own))))])))

(define (->block tree gap)
  (match-define (branch item size children) tree)
  (define half (/ size 2))
  (match children
    ['() (block item size (list (- half)) (list half) 0 '())]
    [(list left right)
     (match-define (and first (block _ _ left-lefts left-rights _ _)) (->block left gap))
     (match-define (and second (block _ _ right-lefts right-rights _ _)) (->block right gap))
     (define spread (exact-ceiling (/ (distance left-rights right-lefts gap) 2)))
     (define lefts (extend (move left-lefts (- spread)) (move right-lefts spread)))
     (define rights (extend (move right-rights spread) (move left-rights (- spread))))
     (block item
            size
            (cons (- half) (move lefts half))
            (cons half (move rights (- half)))
            spread
            (list first second))]))

(define (arrange tree gap)
  (let place ([tree (->block tree gap)] [center 0] [depth 0])
    (match-define (block item size _ _ spread children) tree)
    (placed item size center depth
            (for/list ([child (in-list children)] [side (in-list (list (- spread) spread))])
              (place child (+ center side) (add1 depth))))))
