#lang racket/base

;; The scores of an evaluation history by round, with a plot for each metric.

(require (only-in pict vl-append)
         (only-in plot/no-gui
                  function
                  id-transform
                  lines
                  plot-font-size
                  plot-height
                  plot-legend-anchor
                  plot-pict
                  plot-title
                  plot-width
                  plot-x-ticks
                  plot-x-transform
                  plot-y-transform
                  vrule)
         (only-in plot/utils pre-tick-value ticks ticks-format ticks-layout)
         (only-in racket/dict in-dict)
         (only-in racket/list append*)
         (only-in racket/match match match-define)
         (only-in racket/math exact-ceiling)
         (only-in "../core/evaluation.rkt"
                  booster-first-round
                  booster-history-best
                  history-metrics)
         (only-in "../core/model-contracts.rkt" ->history model->booster)
         (only-in "image.rkt" bitmap-limit check-picture-size write-image)
         (only-in "text.rkt" line-height one-line short-names shorten))

(provide eval-history-renderers
         plot-eval-history)

;; The colors of Okabe and Ito, which people with any color vision can tell apart.
(define colors
  '((0 114 178) (213 94 0) (0 158 115) (204 121 167) (230 159 0) (86 180 233) (0 0 0)))
(define styles '(solid long-dash short-dash dot-dash))

(define (cycle entries i)
  (list-ref entries (modulo i (length entries))))

;; first, best: the number of the first round, and of the best one or #f.
(struct scored (history first best))

(define (->scored history)
  (define scores (->history history))
  (cond
    [(eq? scores history) (scored scores 0 #f)]
    [else
     (define b (model->booster history))
     (scored scores (booster-first-round b) (booster-history-best b))]))

;; -> the ends of an axis with a little room around the numbers. A logarithmic one has no room
;; at 0 or below it.
(define (with-room numbers transform)
  (match (map inexact->exact numbers)
    ['() (values 0 1)]
    [exact
     (define least (apply min exact))
     (define most (apply max exact))
     (define size (if (= least most) (abs most) (- most least)))
     (define room (if (zero? size) 1 (* 1/25 size)))
     (define low (- least room))
     (define any-low? (or (equal? transform id-transform) (not (positive? least))))
     (values (if any-low? low (max low (/ least 2))) (+ most room))]))

;; Whether a score has no neighbour to draw a line to.
(define (lonely? scores)
  (for/or ([before (in-list (cons +nan.0 scores))]
           [score (in-list scores)]
           [after (in-list (append (cdr scores) '(+nan.0)))])
    (and (rational? score) (not (rational? before)) (not (rational? after)))))

(define (metric-renderers s metric width)
  (match-define (scored history start best) s)
  (define-values (sets all-scores)
    (for*/lists (_sets _scores)
                ([(set metrics) (in-dict history)]
                 [(own scores) (in-dict metrics)]
                 #:when (and (equal? own metric) (pair? scores)))
      (values set scores)))
  (define end (+ start (apply max (map length all-scores)) -1))
  (define-values (x-min x-max) (with-room (list start end) (plot-x-transform)))
  (define-values (y-min y-max) 
    (with-room (filter rational? (append* all-scores)) (plot-y-transform)))
  (define curves
    (for/list ([label (in-list (short-names (map one-line sets) (* 1/3 width)))]
               [scores (in-list all-scores)]
               [i (in-naturals)])
      (define color (cycle colors i))
      (define style (cycle styles (quotient i (length colors))))
      (cond
        [(ormap rational? scores)
         (lines (for/list ([score (in-list scores)] [round (in-naturals start)])
                  (vector round score))
                #:x-min x-min
                #:x-max x-max
                #:y-min y-min
                #:y-max y-max
                #:color color
                #:width 2
                #:style style
                #:marker (if (lonely? scores) 'fullcircle 'none)
                #:label label)]
        ;; `lines` would leave it out of the legend.
        [else
         (function (lambda (_) +nan.0) x-min x-max
                   #:y-min y-min
                   #:y-max y-max
                   #:color color
                   #:width 2
                   #:style style
                   #:label label)])))
  (if best
      (append curves
              (list (vrule best #:color "dimgray" #:width 2 #:style 'dot #:label "best round")))
      curves))

(define (eval-history-renderers history #:metric [metric #f])
  (define s (->scored history))
  (metric-renderers s (or metric (car (history-metrics (scored-history s)))) (plot-width)))

(define (round-ticks own first)
  (define (round? tick)
    (define number (pre-tick-value tick))
    (and (integer? number) (>= number first)))
  (define (layout low high)
    (filter round? ((ticks-layout own) low high)))
  (ticks layout (ticks-format own)))

;; Whether a legend above the plot would take more than a third of the height.
(define (crowded? history height)
  (> (* 2 (plot-font-size) (length history)) (* 1/3 height)))

;; Room for a legend beside each of `plots` plots, as long as they fit in a bitmap.
(define (height-for sets plots)
  (define needed (exact-ceiling (* (line-height) (+ 4 (* 4/3 sets)))))
  (max (plot-height) (min needed (quotient bitmap-limit plots))))

(define (plot-eval-history history
                           #:metric [metric #f]
                           #:title [title (plot-title)]
                           #:width [width (plot-width)]
                           #:height [own-height #f]
                           #:out-file [out-file #f])
  (define s (->scored history))
  (define metrics (if metric (list metric) (history-metrics (scored-history s))))
  (define plots (length metrics))
  (define height (or own-height (height-for (length (scored-history s)) plots)))
  (check-picture-size 'plot-eval-history width (* plots height) out-file
                      "#:metric, a smaller size, or an #:out-file of another format than PNG")
  (define pictures
    (parameterize ([plot-x-ticks (round-ticks (plot-x-ticks) (scored-first s))]
                   [plot-legend-anchor (if (crowded? (scored-history s) height)
                                           'outside-right-top
                                           'outside-top)])
      (for/list ([metric (in-list metrics)] [i (in-naturals)])
        (plot-pict (metric-renderers s metric width)
                   #:title (and (zero? i) title)
                   #:x-label "Round"
                   #:y-label (shorten (one-line metric) (* 1/2 height))
                   #:width width
                   #:height height))))
  (define picture
    (match pictures
      [(list one) one]
      [_ (apply vl-append pictures)]))
  (when out-file
    (write-image 'plot-eval-history picture out-file))
  picture)
