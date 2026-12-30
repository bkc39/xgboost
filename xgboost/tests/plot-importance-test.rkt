#lang racket/base

;; `plot-importance` draws the bars of Python's `plot_importance`, with every text inside.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in pict pict-height pict-width text)
           (only-in plot/no-gui
                    plot-font-family
                    plot-font-size
                    plot-height
                    plot-pict
                    plot-pict-bounds
                    plot-pict-plot->dc
                    plot-width
                    renderer2d?)
           (only-in racket/draw make-font)
           (only-in racket/file file->bytes)
           (only-in racket/format ~a ~r)
           (only-in racket/list make-list)
           (only-in racket/match match-define)
           (only-in racket/string string-prefix? string-suffix?)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "../plot.rkt"
           "drawn.rkt"
           (only-in "estimator-data.rkt" X classes labels numbers)
           (only-in "fixtures.rkt" call-with-temporary-directory)
           (only-in "python-fixture.rkt" fixture-ref fixture-value read-fixture)
           (only-in "refusal.rkt" check-refused refused))

  ;; A model of the sum of the features times `weights`, whose names are `names`.
  (define (model-of names weights . params)
    (define rows
      (for/list ([i (in-range 200)])
        (for/list ([j (in-range (length names))]) (sin (* 1.37 (add1 i) (+ j 1.3))))))
    (train (dmatrix rows
                    #:labels (for/list ([row (in-list rows)]) (apply + (map * row weights)))
                    #:feature-names names)
           #:rounds 20
           #:max-depth 3
           #:params params
           #:verbosity 0))

  (define (linear-of names weights)
    (model-of names weights '(booster . "gblinear") '(lambda . 0)))

  (define small (model-of '("a" "b" "c") '(1 2 3)))

  ;; Values that differ from the numbers of the axis.
  (define (marked x)
    (format "=~a" x))

  (define (value-label? one)
    (string-prefix? (label-text one) " ="))

  (define (from-bottom labels)
    (sort labels > #:key label-y))

  ;; Where the numbers of the axis are in the picture.
  (define ((pixels picture) x)
    (match-define (vector pixel _) ((plot-pict-plot->dc picture) (vector x 0)))
    pixel)

  ;; `picture` has these features and marked values from the bottom, and a bar from 0 to each value.
  (define (check-bars picture features scores)
    (define pixel (pixels picture))
    (define labels (from-bottom (drawn-labels picture)))
    (check-equal? (for/list ([one (in-list labels)] #:when (member (label-text one) features))
                    (label-text one))
                  features)
    (check-equal? (map label-text (filter value-label? labels))
                  (for/list ([score (in-list scores)]) (~a " " (marked score) " ")))
    (define bars (drawn-polygons picture))
    (check-equal? (length bars) (length scores))
    (for ([corners (in-list bars)] [score (in-list scores)])
      (define ends (map car corners))
      (check-= (apply min ends) (pixel (min 0 score)) 1)
      (check-= (apply max ends) (pixel (max 0 score)) 1)))

  (test-case "the bars are Python's, for each type and number of features"
    (define fixture (read-fixture "other/importance"))
    (define model (~> fixture (fixture-value 'model) string->bytes/utf-8 model-bytes->booster))
    (for ([plot (in-list (fixture-ref fixture 'plots))])
      (match-define (list type limit names widths) plot)
      (with-check-info (['type type] ['limit limit])
        (check-bars (plot-importance model
                                     #:importance-type type
                                     #:max-num-features limit
                                     #:values-format marked)
                    names
                    widths))))

  ;; A text as plot draws it. The size of a font% is in points, and that of `text` in pixels.
  (define (plot-text string)
    (text string (make-font #:size (plot-font-size) #:family (plot-font-family))))

  ;; Each value is inside the axes, and each other text inside the picture.
  (define (check-inside picture)
    (match-define (vector (vector low high) _) (plot-pict-bounds picture))
    (define pixel (pixels picture))
    (for ([one (in-list (drawn-labels picture))])
      (match-define (label string x y) one)
      (define drawn (plot-text string))
      (define-values (left right)
        (if (value-label? one)
            (values (pixel low) (pixel high))
            (values 0 (pict-width picture))))
      (with-check-info (['text string])
        (check >= x (- left 1))
        (check <= (+ x (pict-width drawn)) (+ right 1))
        (check >= y -1)
        (check <= (+ y (pict-height drawn)) (+ (pict-height picture) 1)))))

  (test-case "no text is cut off"
    (define long
      (for/list ([name (in-list '("age" "bmi" "glucose" "pressure"))])
        (~a "interaction_of_" name "_and_the_number_of_visits_normalised")))
    (for* ([model (in-list (list small
                                 (model-of '("only") '(1))
                                 (model-of long '(1 2 3 4))
                                 (linear-of '("a" "b" "c") '(-3 2 0.5))
                                 (linear-of '("a" "b") '(-3 -1))
                                 (linear-of '("a" "b") '(1e-9 -1e-9))))]
           [width (in-list '(400 900))]
           [format (in-list (list (lambda (x) (marked (~r x #:notation 'exponential)))
                                  (lambda (x) (~a "= " (round x) " % of all"))))])
      (check-inside (plot-importance model #:width width #:values-format format)))
    (define shortened
      (for*/list ([text (in-list (~> (model-of long '(1 2 3 4))
                                     plot-importance
                                     drawn-labels
                                     (map label-text _)))]
                  [parts (in-value (regexp-match #rx"^ ?(inter.*)…(.*)$" text))]
                  #:when parts)
        (match-define (list _ start end) parts)
        (check-true (ormap (lambda (name) (string-prefix? name start)) long) text)
        (check-true (andmap (lambda (name) (string-suffix? name end)) long) text)
        (check-not-false (memv (- (string-length start) (string-length end)) '(0 1)) text)
        text))
    (check-equal? (length shortened) 4)
    (check-not-false (member "a b" (drawn-texts (plot-importance (model-of '("a\nb") '(1)))))))

  (define many (for/list ([i (in-range 40)]) (~a "feature " i)))
  (define wide (model-of many (for/list ([i (in-range 40)]) (- 50 i)) '(num_parallel_tree . 5)
                         '(colsample_bynode . 0.2)))

  (test-case "a picture is high enough for its names, unless its height is given"
    (define picture (plot-importance wide #:importance-type "total_gain"))
    (check >= (pict-height picture) (* 40 (plot-font-size)))
    (define rows
      (for/list ([one (in-list (from-bottom (drawn-labels picture)))]
                 #:when (member (label-text one) many))
        (label-y one)))
    (check-equal? (length rows) 40)
    (for ([below (in-list rows)] [above (in-list (cdr rows))])
      (check >= (- below above) (pict-height (plot-text "feature"))))
    (define columns 700)
    (define widest
      (train (list (make-list columns 1) (make-list columns 0))
             #:labels '(1 0)
             #:rounds 1
             #:params '((booster . "gblinear"))
             #:verbosity 0))
    (parameterize ([plot-font-size (* 4 (plot-font-size))])
      (check-equal? (pict-height (plot-importance widest #:show-values? #f)) 32767))
    (check-equal? (pict-height (plot-importance wide #:height 300)) 300)
    (check-equal? (pict-height (plot-importance wide #:max-num-features 5)) (plot-height))
    (check-equal? (pict-height (plot-importance small)) (plot-height))
    (check-equal? (pict-width (plot-importance small #:width 500)) 500)
    (check-equal? (pict-width (plot-importance small)) (plot-width)))

  (test-case "a linear model has its coefficients, on both sides of 0"
    (define model (linear-of '("a" "b" "c") '(-3 2 0.5)))
    (define picture (plot-importance model #:values-format marked))
    (match-define (hash* ['scores scores]) (booster-feature-score model))
    (define coefficients (sort (f32vector->list scores) <))
    (check < (apply min coefficients) -1)
    (match-define (vector (vector low high) _) (plot-pict-bounds picture))
    (check < low (apply min coefficients))
    (check > high (apply max coefficients))
    (check-bars picture '("a" "c" "b") coefficients))

  (test-case "scores that are not finite numbers are at the ends of the axis"
    (define gains (booster->model-bytes small #:format "json"))
    (define (with-gain gain)
      (model-bytes->booster (regexp-replace #rx#"\"loss_changes\":[[][^],]*" gains
                                            (bytes-append #"\"loss_changes\":[" gain))))
    (for ([(gain text) (in-hash (hash #"Infinity" "+inf.0" #"NaN" "+nan.0"))])
      (define picture (plot-importance (with-gain gain) #:importance-type "gain"))
      (check-not-false (member text (drawn-texts picture)))
      (check-inside picture)))

  (test-case "coefficients that are all 0 have a plot too"
    (check-not-false
     (member "0" (drawn-texts (plot-importance (model-of '("a" "b") '(1 2) '(booster . "gblinear")
                                                         '(alpha . 1e9)))))))

  (test-case "the texts are the given ones, or none"
    (define all (drawn-texts (plot-importance small)))
    (for ([text (in-list '("Feature importance" "Importance score" "Features"))])
      (check-not-false (member text all) text))
    (define bare
      (drawn-texts (plot-importance small #:title #f #:x-label #f #:y-label #f #:show-values? #f
                                    #:values-format marked)))
    (check-false (ormap (lambda (text) (regexp-match? #rx"mportance|Features|=" text)) bare))
    (define named (drawn-texts (plot-importance small #:title "T" #:x-label "X" #:y-label "Y")))
    (check-equal? (length (filter (lambda (text) (member text '("T" "X" "Y"))) named)) 3))

  (test-case "a value has four significant digits"
    (define model (~> (linear-of '("a" "b") '(1 2)) (booster->model-bytes #:format "json")))
    (define (values-with coefficient)
      (~> #rx#"\"weights\":[[][^]]*[]]"
          (regexp-replace model (string->bytes/utf-8 (~a "\"weights\":[" coefficient ",1.0,0.0]")))
          model-bytes->booster
          plot-importance
          drawn-labels
          (map label-text _)))
    (for ([(coefficient expected) (in-hash (hash "0.123456" " 0.1235 "
                                                 "17.0" " 17 "
                                                 "-1234.56" " -1235 "
                                                 "123456.0" " 123500 "
                                                 "0.00012344" " 0.0001234 "
                                                 "0.99996" " 1 "
                                                 "1.23456e9" " 1.235e+09 "
                                                 "1.23456e-9" " 1.235e-09 "))])
      (check-not-false (member expected (values-with coefficient)) coefficient)))

  (test-case "a fit has the plot of its booster, and the renderers those of the plot"
    (define fit (xgb-regressor-fit X numbers #:n-estimators 5 #:max-depth 2))
    (check-equal? (drawn-labels (plot-importance fit))
                  (drawn-labels (plot-importance (xgb-regressor-result-booster fit))))
    (for ([model (in-list (list fit (linear-of '("a" "b") '(-3 2))))])
      (define renderers (importance-renderers model #:max-num-features 2 #:values-format marked))
      (check-true (andmap renderer2d? renderers))
      (define own
        (plot-pict renderers
                   #:title "Feature importance"
                   #:x-label "Importance score"
                   #:y-label "Features"))
      (define whole (plot-importance model #:max-num-features 2 #:values-format marked))
      (check-equal? (drawn-labels own) (drawn-labels whole))
      (check-equal? (drawn-polygons own) (drawn-polygons whole)))
    (check-equal? (length (importance-renderers fit #:show-values? #f)) 1))

  (test-case "a picture is written in the format of the name of its file"
    (call-with-temporary-directory
     (lambda (dir)
       (for ([(name start) (in-hash (hash "a.png" #"\211PNG\r\n"
                                          "b.PDF" #"%PDF-"
                                          "c.svg" #"<?xml"
                                          "d.eps" #"%!PS-Adobe"))])
         (define file (build-path dir name))
         (call-with-output-file file (lambda (out) (write-bytes (make-bytes 1000000) out)))
         (check-equal? (drawn-texts (plot-importance small #:out-file file))
                       (drawn-texts (plot-importance small)))
         (define bytes (file->bytes file))
         (check-equal? (subbytes bytes 0 (bytes-length start)) start name)
         (check < (bytes-length bytes) 1000000 name)))))

  (test-case "another name of a file is refused"
    (for ([name (in-list (list "a.jpg" "a" "png" ".png" "a.png/" "" #"a.png" 'a.png))])
      (check-false (image-path/c name) (~a name))
      (refused contract plot-importance ("image-path/c") (plot-importance small #:out-file name)))
    (for ([name (in-list (list "a.png" "b/a.tar.Png" (string->path "a.svg")))])
      (check-not-false (image-path/c name) (~a name))))

  (test-case "what has no scores to draw is refused"
    (define leaves-only (model-of '("a" "b") '(1 2) '(gamma . 1e12)))
    (define linear (linear-of '("a" "b") '(1 2)))
    (define three-classes
      (train X #:labels (for/list ([one (in-list labels)]) (- 3 (length (member one classes))))
             #:rounds 2
             #:params '((booster . "gblinear") (objective . "multi:softprob") (num_class . 3))
             #:verbosity 0))
    ;; draw: takes one of the two functions.
    (define (both-refused kind pattern draw)
      (check-refused kind 'plot-importance (list pattern) (lambda () (draw plot-importance)))
      (check-refused kind 'importance-renderers (list pattern)
                     (lambda () (draw importance-renderers))))
    (both-refused 'contract
                  "the model is linear and has only \"weight\", its coefficients"
                  (lambda (draw) (draw linear #:importance-type "gain")))
    (both-refused 'contract
                  "\"total_cover\""
                  (lambda (draw) (draw small #:importance-type "gains")))
    (both-refused 'read "no feature has a score" (lambda (draw) (draw leaves-only)))
    (both-refused 'contract "max-num-features" (lambda (draw) (draw small #:max-num-features 0)))
    (for ([(model pattern)
           (in-hash (hash three-classes
                          "the model is linear and has 3 coefficients for each feature"
                          (booster)
                          "the model is not trained"
                          '(("a" . 1))
                          "expected a booster, or the result of a fit"))])
      (both-refused 'contract pattern (lambda (draw) (draw model))))))
