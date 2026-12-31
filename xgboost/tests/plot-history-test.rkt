#lang racket/base

;; `plot-eval-history` draws the scores of each metric by round.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in pict pict-height pict-width)
           (only-in plot/no-gui
                    log-ticks
                    log-transform
                    plot-font-size
                    plot-height
                    plot-legend-anchor
                    plot-pict
                    plot-pict-bounds
                    plot-pict-plot->dc
                    plot-width
                    plot-y-ticks
                    plot-y-transform
                    renderer2d?)
           (only-in racket/file file->bytes)
           (only-in racket/format ~a)
           (only-in racket/list append* append-map argmax first group-by second third)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           "../plot.rkt"
           (only-in "../plot/text.rkt" line-height)
           "drawn.rkt"
           (only-in "estimator-data.rkt" X X-test booster-of numbers numbers-test)
           (only-in "fixtures.rkt" call-with-temporary-directory)
           (only-in "refusal.rkt" check-refused refused)
           (only-in "regression-fit.rkt" deval evals fit params scores-of))

  (define (has-text? picture text)
    (and (member text (drawn-texts picture)) #t))

  ;; A plot of one metric has these rounds and scores as its lines, wherever its axes are.
  (define (check-curves picture curves)
    (define place (plot-pict-plot->dc picture))
    (define drawn (drawn-curves picture))
    (check-equal? (map length drawn) (map length curves))
    (for* ([(curve points) (in-parallel drawn curves)] [(at point) (in-parallel curve points)])
      (match-define (vector x y) (place point))
      (check-= (car at) x 0.01)
      (check-= (cdr at) y 0.01)))

  (define (curve scores #:from [start 0])
    (for/list ([score (in-list scores)] [round (in-naturals start)]) (vector round score)))

  ;; The place of the dotted line, or #f.
  (define (dotted-line picture)
    (define across
      (for/list ([segment (in-list (drawn-segments picture))]
                 #:when (= (first segment) (third segment)))
        (first segment)))
    (define dots (argmax length (group-by values across)))
    (and (> (length dots) 10) (car dots)))

  (define (check-best picture round)
    (match-define (vector x _) ((plot-pict-plot->dc picture) (vector round 0)))
    (check-= (or (dotted-line picture) -1) x 0.01)
    (check-true (has-text? picture "best round")))

  (define (check-no-best picture)
    (check-false (dotted-line picture))
    (check-false (has-text? picture "best round")))

  (define two-metrics (fit #:rounds 6 #:eval-metric '("mae" "rmse")))

  (define (plot-rmse model)
    (plot-eval-history model #:metric "rmse"))

  (test-case "each metric has a plot, one below the other"
    (define whole (plot-eval-history two-metrics))
    (check-equal? (list (pict-width whole) (pict-height whole)) '(400 800))
    (check-equal? (length (drawn-curves whole)) 4)
    (define curves
      (for/list ([metric (in-list '("mae" "rmse"))])
        (check-true (has-text? whole metric))
        (define one (plot-eval-history two-metrics #:metric metric))
        (check-equal? (list (pict-width one) (pict-height one)) '(400 400))
        (check-curves one
                      (for/list ([set (in-list '("train" "eval"))])
                        (curve (scores-of two-metrics set metric))))
        (check-equal? (for/list ([other (in-list '("mae" "rmse"))]) (has-text? one other))
                      (for/list ([other (in-list '("mae" "rmse"))]) (equal? other metric)))
        (drawn-curves one)))
    ;; Recorded points are those in their own plot.
    (check-equal? (drawn-curves whole) (append* curves)))

  (test-case "a model, a fit and their history have the same plot"
    (define fitted
      (xgb-regressor-fit X
                         numbers
                         #:n-estimators 5
                         #:max-depth 2
                         #:eval-set (list (cons X-test numbers-test))))
    (for ([model (in-list (list two-metrics fitted (booster-of fitted)))])
      (define history
        (booster-eval-history (if (booster? model) model (booster-of model))))
      (check-equal? (drawn-curves (plot-eval-history model))
                    (drawn-curves (plot-eval-history history)))))

  (test-case "the dotted line is at the best round"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (define best (booster-best-iteration stopped))
    (check < best (sub1 (booster-boosted-rounds stopped)))
    (check-best (plot-rmse stopped) best)
    (check-no-best (plot-rmse (booster-eval-history stopped)))
    (check-no-best (plot-rmse two-metrics))
    (define saving (early-stopping #:rounds 5 #:save-best? #t))
    (check-best (plot-rmse (fit #:rounds 200 #:callbacks (list saving))) best)
    (define (whole b)
      (booster-slice b 0 (booster-boosted-rounds b)))
    (define slicing (list (training-callback #:after-training whole)))
    (check-best (plot-rmse (fit #:rounds 200 #:early-stopping-rounds 5 #:callbacks slicing)) best))

  (test-case "the best round of an earlier training is not in the plot"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (define rounds (booster-boosted-rounds stopped))
    ;; Refreshes the leaves, from the first round on.
    (define (refreshed . callbacks)
      (fit #:rounds rounds
           #:from stopped
           #:evals (list (cons "eval" deval))
           #:params (append '((process_type . "update") (updater . "refresh")) params)
           #:callbacks callbacks))
    (define without (refreshed))
    (check-equal? (length (scores-of without "eval" "rmse")) rounds)
    (check-equal? (booster-best-iteration without) (booster-best-iteration stopped))
    (check-no-best (plot-rmse without))
    (define with-own (refreshed (early-stopping #:rounds rounds #:maximize? #t)))
    (check-equal? (booster-best-iteration with-own) 0)
    (check-best (plot-rmse with-own) 0)
    (booster-set-attr! stopped "best_iteration" "1")
    (check-best (plot-rmse stopped) (- rounds 6)))

  (test-case "the rounds of a continued model follow those before it"
    (define start (fit #:rounds 4))
    (for ([callbacks (in-list (list (list (early-stopping #:rounds 5))
                                    (list (early-stopping #:rounds 5 #:save-best? #t))))])
      (define model (fit #:rounds 200 #:from start #:callbacks callbacks))
      (define picture (plot-rmse model))
      (check-curves picture
                    (for/list ([set (in-list '("train" "eval"))])
                      (curve (scores-of model set "rmse") #:from 4)))
      (check-best picture (booster-best-iteration model)))
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "start.ubj"))
       (save-model start file)
       (define model (fit #:rounds 3 #:from file))
       (check-curves (plot-rmse model)
                     (for/list ([set (in-list '("train" "eval"))])
                       (curve (scores-of model set "rmse") #:from 4)))))
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (check-no-best (plot-rmse (fit #:rounds 2 #:from stopped))))

  (define (of . scores)
    (list (list "train" (cons "rmse" scores))))

  (test-case "a score that is not a finite number leaves a gap"
    (check-curves (plot-eval-history (of 1.0 2.0 +nan.0 4.0 +inf.0 -inf.0 3.0 2.0 1.0))
                  '((#(6 3.0) #(7 2.0) #(8 1.0)) (#(3 4.0)) (#(0 1.0) #(1 2.0)))))

  (test-case "a score without a neighbour is seen"
    (check-equal? (drawn-points (plot-eval-history (of 1.0 2.0 +nan.0 3.0 4.0))) '())
    (for ([scores (in-list '((1.0) (1.0 +nan.0 2.0 3.0) (1.0 2.0 +nan.0 3.0)))])
      (check-pred pair? (drawn-points (plot-eval-history (apply of scores))) (~a scores))))

  (test-case "a set without a finite score is in the legend"
    (define history (append (of 1.0 2.0) '(("lost" ("rmse" +nan.0 +inf.0)))))
    (define picture (plot-eval-history history))
    (check-curves picture '((#(0 1.0) #(1 2.0))))
    (check-true (has-text? picture "lost"))
    (check-true (has-text? (plot-eval-history (of +nan.0 +nan.0)) "train")))

  (test-case "scores of any size have a plot"
    (for ([scores (in-list '((1.0) (0.0) (0.0 0.0 0.0) (5.0 5.0) (1e-300 2e-300) (1e300 -1e300)
                             (-1e307 1e307)))])
      (check-curves (plot-eval-history (apply of scores)) (list (curve scores)))))

  (test-case "the largest and the smallest numbers have a plot too"
    (for ([scores (in-list '((-1.7e308 1.7e308) (4.9e-324 0.0)))])
      (check-equal? (map length (drawn-curves (plot-eval-history (apply of scores)))) '(2))))

  (test-case "positive scores have a plot with a logarithmic axis"
    (match-define (vector _ (vector low _))
      (plot-pict-bounds (plot-eval-history (of 0.69 1e-9))))
    (check < low -0.01)
    (parameterize ([plot-y-transform log-transform] [plot-y-ticks (log-ticks)])
      (for ([scores (in-list '((0.69 0.1 0.01) (1.0 1e-9) (0.5)))])
        (define history (apply of scores))
        (for ([picture (in-list (list (plot-eval-history history)
                                      (plot-pict (eval-history-renderers history))))])
          (define place (plot-pict-plot->dc picture))
          (match-define (list drawn) (drawn-curves picture))
          ;; plot adds points between the rounds.
          (for ([point (in-list (curve scores))])
            (match-define (vector x y) (place point))
            (check-true (for/or ([at (in-list drawn)])
                          (and (< (abs (- (car at) x)) 0.01) (< (abs (- (cdr at) y)) 0.01)))))))))

  (test-case "sets may have different numbers of rounds, and lack a metric"
    (define history '(("a" ("m" 1.0 2.0 3.0)) ("b" ("m" 2.0) ("n" 1.0)) ("c" ("m"))))
    (check-curves (plot-eval-history history #:metric "m")
                  '((#(0 1.0) #(1 2.0) #(2 3.0)) (#(0 2.0))))
    (check-equal? (length (eval-history-renderers history #:metric "m")) 2)
    (check-equal? (pict-height (plot-eval-history history)) 800))

  (test-case "the ticks are whole rounds"
    ;; The numbers below the plot.
    (define (rounds picture)
      (match-define (vector _ (vector least _)) (plot-pict-bounds picture))
      (match-define (vector _ low) ((plot-pict-plot->dc picture) (vector 0 least)))
      (for*/list ([one (in-list (drawn-labels picture))]
                  #:when (> (label-y one) low)
                  [number (in-value (string->number (label-text one)))]
                  #:when number)
        number))
    (for ([n (in-list '(1 2 3 7 50))])
      (define numbers
        (rounds (plot-eval-history (apply of (for/list ([i (in-range n)]) (+ i 0.0))))))
      (check-true (pair? numbers))
      (check-true (andmap exact-nonnegative-integer? numbers) (~a numbers))))

  (test-case "long names are shortened, and those that differ in the middle keep that"
    (define (long middle)
      (~a "the_patients_of_the_hospital_in_" middle "_who_came_in_the_year_of_the_study"))
    (define history
      (for/list ([city (in-list '("oslo" "rome"))])
        (list (long city) (list (make-string 1000 #\m) 1.0 2.0))))
    (define texts (drawn-texts (plot-eval-history history)))
    (for ([pattern (in-list '(#rx"^….*oslo.*…$" #rx"^….*rome.*…$" #rx"^m+…m+$"))])
      (check-not-false (ormap (lambda (text) (regexp-match? pattern text)) texts) (~a texts))))

  (test-case "many sets leave the plot its height"
    (define history
      (for/list ([i (in-range 7)]) (list (~a "set " i) (list "m" (+ i 1.0) (+ i 0.0)))))
    (define heights (map cdr (append-map values (drawn-curves (plot-eval-history history)))))
    (check > (- (apply max heights) (apply min heights)) 250))

  (define (sets n . metrics)
    (for/list ([i (in-range n)])
      (cons (~a "set " i) (for/list ([metric (in-list metrics)]) (list metric (+ i 1.0) (+ i 0.0))))))

  (test-case "a picture is high enough for its legend, unless its height is given"
    (for* ([size (in-list '(1 2))] [n (in-list '(10 15 60))])
      (parameterize ([plot-font-size (* size (plot-font-size))])
        (define picture (plot-eval-history (sets n "m")))
        (define entries
          (filter (lambda (one) (regexp-match? #rx"^set" (label-text one))) (drawn-labels picture)))
        (check-equal? (length entries) n)
        (check < (+ (apply max (map label-y entries)) (* 3/2 (line-height))) (pict-height picture))))
    (check-equal? (pict-height (plot-eval-history (sets 3 "m"))) (plot-height))
    (check-equal? (pict-height (plot-eval-history (sets 60 "m") #:height 300)) 300)
    (check-equal? (pict-height (plot-eval-history (sets 800 "a" "b" "c"))) 32766))

  (test-case "the renderers draw what the plot does"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (check-equal? (length (eval-history-renderers two-metrics)) 2)
    (define renderers (eval-history-renderers stopped #:metric "rmse"))
    (check-equal? (length renderers) 3)
    (check-true (andmap renderer2d? renderers))
    (define own
      (parameterize ([plot-legend-anchor 'outside-top])
        (plot-pict renderers #:x-label "Round" #:y-label "rmse")))
    (define whole (plot-rmse stopped))
    (check-equal? (drawn-curves own) (drawn-curves whole))
    (check-equal? (dotted-line own) (dotted-line whole)))

  (test-case "the title is above the first plot, and the size that of each"
    (define picture (plot-eval-history two-metrics #:title "Scores" #:width 500 #:height 300))
    (check-equal? (list (pict-width picture) (pict-height picture)) '(500 600))
    (check-true (has-text? picture "Scores"))
    (define titles '("Scores" #f))
    (check-equal? (drawn-curves picture)
                  (append* (for/list ([metric (in-list '("mae" "rmse"))] [title (in-list titles)])
                             (drawn-curves (plot-eval-history two-metrics
                                                              #:metric metric
                                                              #:title title
                                                              #:width 500
                                                              #:height 300)))))
    (parameterize ([plot-width 600])
      (check-equal? (pict-width (plot-eval-history two-metrics)) 600)))

  (test-case "a picture is also written to a file, unless it is too large for PNG"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "a.svg"))
       (check-equal? (drawn-curves (plot-eval-history two-metrics #:out-file file))
                     (drawn-curves (plot-eval-history two-metrics)))
       (check-regexp-match #rx#"^<[?]xml" (file->bytes file))
       (define png (build-path dir "a.png"))
       (define problem "more than 32767 pixels in width or height; try #:metric")
       (for ([out-file (in-list (list png #f))])
         (refused read plot-eval-history (problem "height: 32768")
                  (plot-eval-history two-metrics #:height 16384 #:out-file out-file)))
       (check-false (file-exists? png))
       (define high (plot-eval-history two-metrics #:height 16384 #:out-file file))
       (check-equal? (pict-height high) 32768))))

  (test-case "what has no such scores is refused"
    (define (both-refused pattern model)
      (for ([who (in-list '(plot-eval-history eval-history-renderers))]
            [draw (in-list (list plot-eval-history eval-history-renderers))])
        (check-refused 'contract who (list pattern) (lambda () (draw model)))))
    (define loaded (model-bytes->booster (booster->model-bytes two-metrics)))
    (define no-evals "the model has no evaluation history; train it with #:evals")
    (for ([model (in-list (list loaded
                                (booster-slice two-metrics 0 2)
                                (fit #:rounds 0 #:evals evals)
                                (fit #:rounds 2 #:evals '())
                                (booster)))])
      (both-refused no-evals model))
    (both-refused "the model has no evaluation history; fit it with #:eval-set"
                  (xgb-regressor-fit X numbers #:n-estimators 2))
    (for ([empty (in-list '(() (("train")) (("train" ("rmse")))))])
      (both-refused "the evaluation history has no scores" empty))
    (for ([other (in-list (list 7 "model" '(("train" ("rmse" "1.0")))
                                (eval-history->dataframe (booster-eval-history two-metrics))))])
      (both-refused "expected a booster, the result of a fit, or an evaluation history" other))
    (for ([metric (in-list '("auc" rmse 1))])
      (refused contract plot-eval-history ("the metrics are \"mae\", \"rmse\"")
               (plot-eval-history two-metrics #:metric metric))
      (refused contract eval-history-renderers ("the metrics are \"mae\", \"rmse\"")
               (eval-history-renderers two-metrics #:metric metric)))
    (refused contract plot-eval-history ("image-path/c")
             (plot-eval-history two-metrics #:out-file "a.jpg"))))
