#lang racket/base

;; What a picture draws, by its structure and not its pixels.

(require (only-in pict draw-pict)
         (only-in racket/class new send)
         (only-in racket/draw record-dc%)
         (only-in racket/list filter-map first last remove-duplicates)
         (only-in racket/match == match match-define match-lambda)
         (only-in racket/string string-trim)
         (only-in threading ~>))

(provide drawn-boxes
         drawn-curves
         drawn-labels
         drawn-lines
         drawn-points
         drawn-polygons
         drawn-segments
         drawn-texts
         (struct-out label))

;; The arguments of each call of the drawing method `command`, in order.
(define (drawn picture command)
  (define dc (new record-dc% [width 2000] [height 2000]))
  (draw-pict picture dc 0 0)
  (let loop ([x (send dc get-recorded-datum)])
    (match x
      [(list* (== command) (? list? arguments)) (list arguments)]
      [(cons a b) (append (loop a) (loop b))]
      [_ '()])))

(define (drawn-texts picture)
  (define (trimmed arguments)
    (string-trim (car arguments)))
  (remove-duplicates (map trimmed (drawn picture 'draw-text))))

;; A text that is not turned, and its top left corner.
(struct label (text x y) #:transparent)

;; plot draws a text several times, a pixel apart, for its outline.
(define (same-label? a b)
  (define (near? coordinate)
    (< (abs (- (coordinate a) (coordinate b))) 3))
  (and (equal? (label-text a) (label-text b)) (near? label-x) (near? label-y)))

(define drawn-label
  (match-lambda
    [(list text x y _ ... 0) (label text x y)] ;; noqa
    [_ #f]))

(define (drawn-labels picture)
  (~> (drawn picture 'draw-text) (filter-map drawn-label _) (remove-duplicates same-label?)))

;; The boxes of a tree, whose corners are round, each as (list left top width height).
(define (drawn-boxes picture)
  (for/list ([arguments (in-list (drawn picture 'draw-path))])
    (match-define (list* (list (list outline)) left top _) arguments)
    (define ends (filter pair? outline))
    (list left top (apply max (map car ends)) (apply max (map cdr ends)))))

;; The lines of a tree, also as (list left top width height).
(define (drawn-lines picture)
  (match-define (cons _background lines) (drawn picture 'draw-rectangle))
  lines)

;; The lines of a plot, each as its points from left to right. The legend has a closed frame.
(define (drawn-curves picture)
  (for/list ([points (in-list (map car (drawn picture 'draw-lines)))]
             #:unless (and (pair? (cdr points)) (equal? (first points) (last points))))
    (sort points < #:key car)))

;; The straight lines of a plot, such as the ticks and the dots of a vrule, each as
;; (list x y other-x other-y).
(define (drawn-segments picture)
  (drawn picture 'draw-line))

;; The points of a plot, each as (list left top width height).
(define (drawn-points picture)
  (drawn picture 'draw-ellipse))

;; The corners of each.
(define (drawn-polygons picture)
  (map car (drawn picture 'draw-polygon)))

(module+ test
  (require (only-in pict dc)
           rackunit)

  ;; The doubles 2.9 and 4.9 are more than 2 apart.
  (define (draw-twice dc _x _y)
    (for ([left (in-list '(2.9 4.9))])
      (send dc draw-text "a" left 0 #f 0 0)))
  (check-equal? (drawn-labels (dc draw-twice 20 20)) (list (label "a" 2.9 0))))
