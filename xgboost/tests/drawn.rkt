#lang racket/base

;; What a picture draws, by its structure and not its pixels.

(require (only-in pict draw-pict)
         (only-in racket/class new send)
         (only-in racket/draw record-dc%)
         (only-in racket/list filter-map remove-duplicates)
         (only-in racket/match == match match-lambda)
         (only-in racket/string string-trim)
         (only-in threading ~>))

(provide drawn-labels
         drawn-polygons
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
    (<= (abs (- (coordinate a) (coordinate b))) 2))
  (and (equal? (label-text a) (label-text b)) (near? label-x) (near? label-y)))

(define drawn-label
  (match-lambda
    [(list text x y _ ... 0) (label text x y)] ;; noqa
    [_ #f]))

(define (drawn-labels picture)
  (~> (drawn picture 'draw-text) (filter-map drawn-label _) (remove-duplicates same-label?)))

;; The corners of each.
(define (drawn-polygons picture)
  (map car (drawn picture 'draw-polygon)))
