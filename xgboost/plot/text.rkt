#lang racket/base

;; The numbers and names in a plot.

(require (only-in pict pict-height pict-width text)
         (only-in plot/no-gui plot-font-face plot-font-family plot-font-size)
         (only-in racket/class send)
         (only-in racket/draw the-font-list)
         (only-in racket/format ~r)
         (only-in racket/math exact-round order-of-magnitude))

(provide four-digits
         line-height
         shorten
         text-width)

;; Four significant digits, with an exponent only for sizes that need many zeros.
(define (four-digits x)
  (cond
    [(not (rational? x)) (number->string x)]
    [(zero? x) "0"]
    [else
     (define magnitude (order-of-magnitude (abs (inexact->exact x))))
     (if (<= -4 magnitude 6)
         (~r (round-to x (- magnitude 3)) #:precision (max 0 (- 3 magnitude)))
         (~r x #:notation 'exponential #:precision 3))]))

;; x, to the nearest multiple of a power of ten.
(define (round-to x power)
  (define unit (expt 10 power))
  (* unit (round (/ (inexact->exact x) unit))))

;; A string as plot draws it. The sizes of `text` are pixels, and those of plot points.
(define (plot-text string)
  (define size (max 1 (min 255 (exact-round (plot-font-size)))))
  (define face (plot-font-face))
  (define family (plot-font-family))
  (text string
        (if face
            (send the-font-list find-or-create-font size face family 'normal 'normal)
            (send the-font-list find-or-create-font size family 'normal 'normal))))

(define (text-width string)
  (pict-width (plot-text string)))

(define (line-height)
  (pict-height (plot-text "Ag")))

;; The name, or as much of its start and end as is no wider than `limit`.
(define (shorten name limit)
  (define (kept letters)
    (define end (quotient letters 2))
    (string-append (substring name 0 (- letters end))
                   "…"
                   (substring name (- (string-length name) end))))
  (cond
    [(<= (text-width name) limit) name]
    [else
     (for*/last ([letters (in-range 2 (string-length name))]
                 [short (in-value (kept letters))]
                 #:break (and (> letters 2) (> (text-width short) limit)))
       short)]))
