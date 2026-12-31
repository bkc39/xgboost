#lang racket/base

;; `plot-importance` draws the bars of Python's `plot_importance`, with every text inside.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in pict pict-height pict-width text)
           (only-in plot/no-gui
                    discrete-histogram-skip
                    label-angle
                    no-ticks
                    plot-font-face
                    plot-font-family
                    plot-font-size
                    plot-height
                    plot-pict
                    plot-pict-bounds
                    plot-pict-plot->dc
                    plot-width
                    plot-y-ticks
                    renderer2d?
                    vrule)
           (only-in racket/dict in-dict)
           (only-in racket/draw make-font)
           (only-in racket/file file->bytes)
           (only-in racket/format ~a ~r)
           (only-in racket/list indexes-of make-list)
           (only-in racket/match match-define)
           (only-in racket/math exact-ceiling)
           (only-in racket/string
                    string-contains?
                    string-join
                    string-prefix?
                    string-suffix?
                    string-trim)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "../plot.rkt"
           (only-in "../plot/text.rkt" text-width)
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

  ;; A linear model with these coefficients, texts of JSON numbers, for x0, x1 and so on.
  (define (linear-with . coefficients)
    (define features (for/list ([i (in-range (length coefficients))]) (~a "x" i)))
    (define ones (make-list (length features) 1))
    (define model (booster->model-bytes (linear-of features ones) #:format "json"))
    (define edited (~a "\"weights\":[" (string-join coefficients ",") ",0.0]"))
    (model-bytes->booster
     (regexp-replace #rx#"\"weights\":[[][^]]*[]]" model (string->bytes/utf-8 edited))))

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

  ;; `picture` has these features and marked values from the bottom, each value as high as its
  ;; feature, and a bar from 0 to each of `ends`.
  (define (check-bars picture features scores [ends scores])
    (define pixel (pixels picture))
    (define labels (from-bottom (drawn-labels picture)))
    (define feature-labels (filter (lambda (one) (member (label-text one) features)) labels))
    (define value-labels (filter value-label? labels))
    (check-equal? (map label-text feature-labels) features)
    (check-equal? (map label-text value-labels)
                  (for/list ([score (in-list scores)]) (~a " " (marked score) " ")))
    (for ([feature (in-list feature-labels)] [value (in-list value-labels)])
      (check-= (label-y feature) (label-y value) 1))
    (define bars (drawn-polygons picture))
    (check-equal? (length bars) (length scores))
    (for ([corners (in-list bars)] [end (in-list ends)])
      (define sides (map car corners))
      (check-= (apply min sides) (pixel (min 0 end)) 1)
      (check-= (apply max sides) (pixel (max 0 end)) 1)))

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
    (text string
          (make-font #:size (plot-font-size) #:family (plot-font-family) #:face (plot-font-face))))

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

  (define long
    (for/list ([name (in-list '("age" "bmi" "glucose" "pressure"))])
      (~a "interaction_of_" name "_and_the_number_of_visits_normalised")))

  (test-case "no text is cut off"
    (for* ([model (in-list (list small
                                 (model-of '("only") '(1))
                                 (model-of long '(1 2 3 4))
                                 (linear-of '("a" "b" "c") '(-3 2 0.5))
                                 (linear-of '("a" "b") '(-3 -1))
                                 (linear-of '("a" "b") '(1e-9 -1e-9))))]
           [(width face) (in-dict '((400 . #f) (900 . #f) (400 . "monospace")))]
           [format (in-list (list (lambda (x) (marked (~r x #:notation 'exponential)))
                                  (lambda (x) (~a "= " (round x) " % of all"))))])
      (parameterize ([plot-font-face face])
        (check-inside (plot-importance model #:width width #:values-format format)))))

  (test-case "a long name is shortened, and those that differ in the middle keep that"
    ;; The names have two fifths of the picture: room for the shared start and end in any font.
    (define width (exact-ceiling (* 5/2 (text-width "interaction…normalised"))))
    (define texts
      (drawn-texts (plot-importance (model-of (cons "short" long) '(1 2 3 4 5)) #:width width)))
    (check-not-false (member "short" texts))
    (for ([middle (in-list '("_age_" "_bmi_" "_glucose_" "_pressure_"))])
      (check-equal? (length (filter (lambda (text) (string-contains? text middle)) texts)) 1 middle))
    (define alone (plot-importance (model-of (list (car long)) '(1))))
    (match-define (list start end)
      (for*/first ([text (in-list (drawn-texts alone))]
                   [parts (in-value (regexp-match #rx"^(inter.*)…(.*)$" text))]
                   #:when parts)
        (cdr parts)))
    (check-true (string-prefix? (car long) start) start)
    (check-true (string-suffix? (car long) end) end)
    (check-not-false (memv (- (string-length start) (string-length end)) '(0 1))))

  (test-case "names that differ only in their white space have a label each"
    (define labels (drawn-labels (plot-importance (model-of '("a\nb" "a b" "a\tb") '(1 2 3)))))
    (define texts (for/list ([one (in-list labels)]) (string-trim (label-text one))))
    (check-equal? (length (indexes-of texts "a b")) 3))

  (test-case "a picture too narrow for its texts has its bars"
    (check-equal? (pict-width (plot-importance (train X #:labels numbers #:verbosity 0) #:width 30))
                  30)
    (define (long-format x)
      (~a (marked x) (make-string 60 #\w)))
    (define picture
      (plot-importance (linear-with "1.0" "2.0" "3.0") #:width 200 #:values-format long-format))
    (match-define (vector (vector low _) _) (plot-pict-bounds picture))
    (check-equal? low 0)
    (define ends
      (for/list ([corners (in-list (drawn-polygons picture))]) (apply max (map car corners))))
    (check-equal? (length ends) 3)
    (check-true (apply < ends) (~a ends)))

  (test-case "the user's parameters move no value from its bar"
    (define model (linear-with "3.0" "1.0" "2.0"))
    (parameterize ([discrete-histogram-skip 2] [label-angle 1])
      (check-bars (plot-importance model #:values-format marked) '("x1" "x2" "x0") '(1.0 2.0 3.0))))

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

  (test-case "scores that are not finite numbers end at the ends of the others, and NaN at 0"
    (check-bars (plot-importance (linear-with "Infinity" "-Infinity" "NaN" "2.0" "-1.0")
                                 #:values-format marked)
                '("x2" "x1" "x4" "x3" "x0")
                '(+nan.0 -inf.0 -1.0 2.0 +inf.0)
                '(0 -1 -1 2 2))
    (define gains (booster->model-bytes small #:format "json"))
    (define (with-gain gain)
      (model-bytes->booster (regexp-replace #rx#"\"loss_changes\":[[][^],]*" gains
                                            (bytes-append #"\"loss_changes\":[" gain))))
    (for ([(gain text) (in-hash (hash #"Infinity" "+inf.0" #"NaN" "+nan.0"))])
      (define picture (plot-importance (with-gain gain) #:importance-type "gain"))
      (check-not-false (member text (drawn-texts picture)))
      (check-inside picture)))

  (test-case "a linear model from a file without its number of rounds has its coefficients"
    (define model (booster->model-bytes (linear-with "1.0" "2.0") #:format "json"))
    (define old (regexp-replace #rx#"\"boosted_rounds\":[0-9]+," model #""))
    (check-false (equal? old model))
    (check-bars (plot-importance (model-bytes->booster old) #:values-format marked)
                '("x0" "x1")
                '(1.0 2.0)))

  (test-case "NaN is the smallest score"
    (define model (linear-with "5.0" "NaN" "1.0" "4.0" "2.0" "3.0"))
    (check-bars (plot-importance model #:values-format marked)
                '("x1" "x2" "x4" "x5" "x3" "x0")
                '(+nan.0 1.0 2.0 3.0 4.0 5.0)
                '(0 1 2 3 4 5))
    (check-bars (plot-importance model #:max-num-features 3 #:values-format marked)
                '("x5" "x3" "x0")
                '(3.0 4.0 5.0)))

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
    (define (values-with coefficient)
      (~> (linear-with coefficient "1.0") plot-importance drawn-labels (map label-text _)))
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
    (for* ([model (in-list (list fit (linear-of '("a" "b") '(-3 2))))] [width (in-list '(400 700))])
      (parameterize ([plot-width width])
        (define renderers (importance-renderers model #:max-num-features 2 #:values-format marked))
        (check-true (andmap renderer2d? renderers))
        (define own
          (plot-pict renderers
                     #:title "Feature importance"
                     #:x-label "Importance score"
                     #:y-label "Features"))
        (define whole (plot-importance model #:max-num-features 2 #:values-format marked))
        (check-equal? (drawn-labels own) (drawn-labels whole))
        (check-equal? (drawn-polygons own) (drawn-polygons whole))))
    (check-equal? (length (importance-renderers fit #:show-values? #f)) 1))

  (test-case "with another renderer and no-ticks, the features keep their names"
    (define texts
      (parameterize ([plot-y-ticks no-ticks])
        (drawn-texts (plot-pict (list (importance-renderers small) (vrule 1))))))
    (for ([name (in-list '("a" "b" "c"))])
      (check-not-false (member name texts) name))
    (check-false (ormap (lambda (text) (regexp-match? #rx"[|]" text)) texts)))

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

  (test-case "a picture that is too large for PNG is refused"
    (call-with-temporary-directory
     (lambda (dir)
       (refused read plot-importance ("a PNG file has at most 32767 pixels" "height: 32768")
                (plot-importance small #:height 32768 #:out-file (build-path dir "a.png"))))))

  (test-case "what has no scores to draw is refused"
    (define leaves-only (model-of '("a" "b") '(1 2) '(gamma . 1e12)))
    (define no-rounds
      (train X #:labels numbers #:rounds 0 #:params '((booster . "gblinear")) #:verbosity 0))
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
    (for ([model (in-list (list leaves-only no-rounds))])
      (both-refused 'read "no feature has a score" (lambda (draw) (draw model))))
    (both-refused 'contract "max-num-features" (lambda (draw) (draw small #:max-num-features 0)))
    (for ([(model pattern)
           (in-hash (hash three-classes
                          "the model is linear and has 3 coefficients for each feature"
                          (booster)
                          "the model is not trained"
                          '(("a" . 1))
                          "expected a booster, or the result of a fit"))])
      (both-refused 'contract pattern (lambda (draw) (draw model))))))
