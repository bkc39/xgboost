#lang racket/base

;; A bar for the score of each feature, as Python's `plot_importance` draws them.

(require (only-in ffi/vector f32vector f32vector->list)
         (only-in plot/no-gui discrete-histogram plot-height plot-pict plot-width point-label)
         (only-in racket/list take-right)
         (only-in racket/match == match match-define)
         (only-in racket/math exact-ceiling nan?)
         (only-in "../core/booster.rkt" booster-feature-score)
         (only-in "../core/model-contracts.rkt" model->booster)
         (only-in "image.rkt" bitmap-limit write-image)
         (only-in "text.rkt" four-digits line-height short-names text-width))

(provide importance-renderers
         plot-importance)

(define (lower? a b)
  (and (not (nan? b)) (or (nan? a) (< a b))))

;; XGBoost has an error for a linear model without rounds.
(define (no-coefficients? e)
  (and (exn:fail? e) (regexp-match? #rx"Model is not initialized" (exn-message e))))

;; -> pairs of a name and a score, the largest last. Equal ones keep the order of the features.
(define (importances who model importance-type limit)
  (match-define (hash* ['features names] ['scores scores])
    (with-handlers ([no-coefficients? (lambda (_) (hash 'features '() 'scores (f32vector)))])
      (booster-feature-score (model->booster model) #:importance-type importance-type #:who who)))
  (when (null? names)
    (raise-arguments-error who "no feature has a score"
                           "model" model
                           "importance type" importance-type))
  (define ascending (sort (map cons names (f32vector->list scores)) lower? #:key cdr))
  (if limit (take-right ascending (min limit (length ascending))) ascending))

;; Of the names, at most this part of the width.
(define names-share 2/5)

;; Neighbours with the same label would share one, so the second has a space before it.
(define (tick-labels names width)
  (define lines (for/list ([name (in-list names)]) (regexp-replace* #px"\\s" name " ")))
  (for/fold ([labels '()] #:result (reverse labels))
            ([label (in-list (short-names lines (* names-share width)))])
    (cons (match labels
            [(cons (== label) _) (string-append " " label)]
            [_ label])
          labels)))

;; The width of the widest of the texts. plot draws each between two spaces.
(define (room texts)
  (apply max 0 (for/list ([text (in-list texts)]) (text-width (string-append " " text " ")))))

;; The bars and their values. The axis has room for the values, as plot leaves out a text that
;; starts outside, and cuts one that ends there.
(define (bars entries show-values? values-format width)
  (match-define (list (cons names scores) ...) entries) ;; noqa
  (define labels (tick-labels names width))
  (define finite (filter rational? scores))
  (define least (apply min 0 finite))
  (define most (apply max 0 finite))
  (define (end score)
    (if (nan? score) 0 (max least (min most score))))
  (define texts (if show-values? (map values-format scores) '()))
  (define (on-side left?)
    (for/list ([text (in-list texts)] [score (in-list scores)]
               #:when (eq? left? (negative? score)))
      text))
  (define left (room (on-side #t)))
  (define right (room (on-side #f)))
  (define area (- width (room labels) (* 3 (line-height))))
  (define pixel (/ (- most least) (max (- area left right) (* 1/20 width))))
  (cons (discrete-histogram (for/list ([label (in-list labels)] [score (in-list scores)])
                              (vector label (end score)))
                            #:invert? #t
                            #:skip 1
                            #:y-min (- least (* pixel left))
                            #:y-max (+ most (* pixel right)))
        (for/list ([text (in-list texts)] [score (in-list scores)] [i (in-naturals)])
          (point-label (vector (end score) (+ i 1/2))
                       text
                       #:anchor (if (negative? score) 'right 'left)
                       #:angle 0
                       #:point-size 0))))

(define (importance-renderers model
                              #:importance-type [importance-type "weight"]
                              #:max-num-features [max-num-features #f]
                              #:show-values? [show-values? #t]
                              #:values-format [values-format four-digits])
  (bars (importances 'importance-renderers model importance-type max-num-features)
        show-values?
        values-format
        (plot-width)))

(define (height-for rows)
  (define needed (exact-ceiling (* (line-height) (+ 5 (* 5/4 rows)))))
  (max (plot-height) (min needed bitmap-limit)))

(define (plot-importance model
                         #:importance-type [importance-type "weight"]
                         #:max-num-features [max-num-features #f]
                         #:show-values? [show-values? #t]
                         #:values-format [values-format four-digits]
                         #:title [title "Feature importance"]
                         #:x-label [x-label "Importance score"]
                         #:y-label [y-label "Features"]
                         #:width [width (plot-width)]
                         #:height [height #f]
                         #:out-file [out-file #f])
  (define entries (importances 'plot-importance model importance-type max-num-features))
  (define picture
    (plot-pict (bars entries show-values? values-format width)
               #:title title
               #:x-label x-label
               #:y-label y-label
               #:width width
               #:height (or height (height-for (length entries)))))
  (when out-file
    (write-image 'plot-importance picture out-file))
  picture)
