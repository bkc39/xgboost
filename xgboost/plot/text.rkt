#lang racket/base

;; The numbers and names in a plot.

(require (only-in pict pict-height pict-width text)
         (only-in plot/no-gui plot-font-face plot-font-family plot-font-size)
         (only-in racket/class send)
         (only-in racket/draw the-font-list)
         (only-in racket/format ~r)
         (only-in racket/list group-by remove-duplicates take-common-prefix)
         (only-in racket/match match)
         (only-in racket/math exact-round order-of-magnitude))

(provide four-digits
         line-height
         one-line
         plot-text
         short-names
         shorten
         text-width
         threshold-digits)

;; x with the number of significant digits that `digits-for` gives for its order of magnitude,
;; and an exponent only for sizes that need many zeros, those above `largest` or below -4.
(define (significant x digits-for largest)
  (cond
    [(not (rational? x)) (number->string x)]
    [(zero? x) "0"]
    [else
     (define magnitude (order-of-magnitude (abs (inexact->exact x))))
     (define decimals (- (digits-for magnitude) 1 magnitude))
     (if (<= -4 magnitude largest)
         (~r (round-to x (- decimals)) #:precision (max 0 decimals))
         (~r x #:notation 'exponential #:precision (+ magnitude decimals)))]))

(define (four-digits x)
  (significant x (lambda (_magnitude) 4) 6))

;; A threshold has six digits, or all of its whole part. XGBoost keeps nine at most.
(define (threshold-digits x)
  (significant x (lambda (magnitude) (if (> magnitude 9) 9 (max 6 (add1 magnitude)))) 9))

;; plot and pict draw one line, and a control character as a box.
(define (one-line name)
  (regexp-replace* #px"\\p{Cc}|\\p{Zl}|\\p{Zp}" name " "))

;; x, to the nearest multiple of a power of ten. A half goes up, so that the same whole numbers
;; are below the result as are below x.
(define (round-to x power)
  (define unit (expt 10 power))
  (* unit (floor (+ (/ (inexact->exact x) unit) 1/2))))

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

;; The name, or as much of its start and end as is no wider than `limit`, but at least a letter
;; of each.
(define (shorten name limit)
  (define (kept letters)
    (define end (quotient letters 2))
    (string-append (substring name 0 (- letters end))
                   "…"
                   (substring name (- (string-length name) end))))
  (cond
    [(or (< (string-length name) 3) (<= (text-width name) limit)) name]
    [else
     (for*/last ([letters (in-range 2 (string-length name))]
                 [short (in-value (kept letters))]
                 #:break (and (> letters 2) (> (text-width short) limit)))
       short)]))

;; How many letters all the names start with, given as lists of letters.
(define (shared-letters names)
  (length (for/fold ([shared (car names)]) ([name (in-list (cdr names))])
            (take-common-prefix shared name))))

;; The letters of the name from `start` to `end`, and as many around them as are no wider than
;; `limit`.
(define (middle name start end limit)
  (define all (string-length name))
  (define (part around)
    (define from (max 0 (- start around)))
    (define to (min all (+ end around)))
    (string-append (if (zero? from) "" "…") (substring name from to) (if (= to all) "" "…")))
  (for*/last ([around (in-range all)]
              [text (in-value (part around))]
              #:break (and (positive? around) (> (text-width text) limit)))
    text))

;; Different names that would look the same, shortened at the start and end that they share.
(define (shorten-twins names limit)
  (define letters (map string->list names))
  (define start (shared-letters letters))
  (define rest (- (apply min (map length letters)) start))
  (define end (min rest (shared-letters (map reverse letters))))
  (for/list ([name (in-list names)])
    (shorten (middle name start (- (string-length name) end) limit) limit)))

;; A text for each name, no wider than `limit`.
(define (short-names names limit)
  (define (own twins)
    (match twins
      [(list name) (list (shorten name limit))]
      [_ (shorten-twins twins limit)]))
  (define alike (group-by (lambda (name) (shorten name limit)) (remove-duplicates names)))
  (define texts
    (for*/hash ([twins (in-list alike)] [(name text) (in-parallel twins (own twins))])
      (values name text)))
  (for/list ([name (in-list names)]) (hash-ref texts name)))
