#lang racket/base

;; The names in a plot, shortened. The limits are widths of texts, as the fonts differ.

(module+ test
  (require (only-in pict pict-width text)
           (only-in plot/no-gui plot-font-face plot-font-size)
           (only-in racket/draw make-font)
           (only-in racket/format ~s)
           (only-in racket/list check-duplicates)
           (only-in racket/string string-contains? string-prefix? string-trim)
           rackunit
           "../plot/text.rkt")

  (test-case "a name keeps its start and end, and one of two letters stays"
    (check-equal? (map (lambda (name) (shorten name 5)) '("" "a" "ab" "abc" "abcd"))
                  '("" "a" "ab" "a…c" "a…d"))
    (check-equal? (shorten "abcdefgh" (text-width "abcdefgh")) "abcdefgh")
    (check-equal? (shorten "aaaaaaaa" (text-width "aa…a")) "aa…a"))

  (test-case "names that would look the same keep the letters in which they differ"
    (define (long-name first middle)
      (string-append first "_of_" middle "and_the_number_of_visits_normalised"))
    (define limit (text-width "interaction…normalised"))
    ;; Checks that each text is a part of its name with its letters of `middles`, and differs.
    (define (check-parts names middles [widest limit])
      (define texts (short-names names widest))
      (check-false (check-duplicates texts) (~s texts))
      (for ([text (in-list texts)] [name (in-list names)] [middle (in-list middles)])
        (check <= (text-width text) widest)
        (check-true (string-contains? name (string-trim text "…")) text)
        (check-true (string-contains? text middle) text)
        (check-equal? (string-prefix? text "…") (not (string-prefix? name (string-trim text "…")))))
      texts)
    (define middles '("_age_" "_bmi_" "_" "_pressure_"))
    (define names
      (for*/list ([first (in-list '("interaction" "difference"))] [middle (in-list middles)])
        (long-name first (substring middle 1))))
    (check-parts names (append middles middles))
    (check-parts '("mean_of_the_last_1_months_of_the_level" "mean_of_the_last_11_months_of_the_level")
                 '("last_1_" "last_11_"))
    ;; Narrow letters after the difference leave room for all of the start.
    (define (narrow letter)
      (string-append "WWWW" letter (make-string 20 #\i) (make-string 12 #\W)))
    (check-parts (map narrow '("a" "b")) '("a" "b") (text-width "WWW…WWW"))
    (check-equal? (short-names (list "age" (car names) "age") limit)
                  (list "age" (shorten (car names) limit) "age")))

  (test-case "a width is that of the font of the plot"
    (for* ([face (in-list '("monospace" "sans-serif"))] [string (in-list '("iiiii" "WWWWW"))])
      (parameterize ([plot-font-face face])
        (check-= (text-width string)
                 (pict-width (text string (make-font #:size (plot-font-size) #:face face)))
                 1e-6)))))
