#lang scribble/lp2

@(require (for-label (only-in polars dataframe series)
                     racket/base
                     racket/file
                     racket/list
                     xgboost))

@section[#:tag "ex-categorical"]{Categorical columns}

The maker of a car says much about its price, and is not a number. XGBoost can split
on such a column directly: one side of a split gets some of the makers, and the other
side the rest. This example trains on a column of text, and then predicts the prices of
other cars, one of them by a maker that is new.

@chunk[<r32-require>
(require (only-in polars dataframe series)
         racket/file
         racket/list
         xgboost)]

@chunk[<r32-provide>
(provide run-example)]

@bold{The data.} Prices, in thousands, that depend on the maker and fall with the age.
Every fourth car is held out:

@chunk[<r32-data>
  (define makers '("Skoda" "Audi" "Fiat" "Volvo" "Opel"))
  (define new-prices (hash "Skoda" 24.0 "Audi" 42.0 "Fiat" 15.0 "Volvo" 38.0 "Opel" 20.0))
  (define (maker i)
    (list-ref makers (modulo (* i 3) 5)))
  (define (age i)
    (modulo (* i 7) 13))
  (define (price i)
    (* (hash-ref new-prices (maker i)) (expt 0.9 (age i))))
  (define (cars rows)
    (dataframe (list (series (map maker rows) #:name "maker")
                     (series (map age rows) #:name "age")
                     (series (map price rows) #:name "price"))))
  (define-values (held-out others)
    (partition (lambda (i) (zero? (modulo i 4))) (range 240)))]

@bold{Training.} @racket[#:categorical #t] makes every column of text a categorical
feature. Without it, text is an error. To compare, a second model knows only the age:

@chunk[<r32-train>
  (define (fit columns)
    (train (cars others)
           #:labels "price"
           #:columns columns
           #:categorical #t
           #:objective "reg:squarederror"
           #:max-depth 4
           #:verbosity 0
           #:rounds 40))
  (define model (fit '("maker" "age")))
  (define age-model (fit '("age")))]

@bold{Predicting.} The model keeps the makers that it has seen, and reads later tables by
them. So a table with one car gives the same price as one with all of them:

@chunk[<r32-predict>
  (define (mean-error trained)
    (define predictions
      (predict trained (cars held-out) #:columns (booster-feature-names trained)))
    (define errors
      (for/list ([prediction (in-list predictions)] [i (in-list held-out)])
        (abs (- prediction (price i)))))
    (/ (apply + errors) (length errors)))
  (define (price-of trained name years)
    (first (predict trained
                    (dataframe (list (series (list name) #:name "maker")
                                     (series (list years) #:name "age")))
                    #:unseen-category 'missing)))]

@bold{A new maker.} A maker that the model has not seen is an error, unless
@racket[#:unseen-category] is @racket['missing], as above. The car then has no maker.

@bold{Saving.} The categories are saved with the model:

@chunk[<r32-save>
  (define file (make-temporary-file "cars-~a.ubj"))
  (save-model model file)
  (define loaded (load-model file))
  (delete-file file)]

The harness @filepath{test/32-categorical.rkt} prints the categories and the errors of
both models.

@chunk[<r32-run>
(define (run-example)
  <r32-data>
  <r32-train>
  <r32-predict>
  <r32-save>
  (hash 'categories (booster-categories loaded)
        'error (mean-error model)
        'error-without-maker (mean-error age-model)
        'volvo (price-of model "Volvo" 2)
        'volvo-after-loading (price-of loaded "Volvo" 2)
        'new-maker (price-of loaded "Tatra" 2)))]

@chunk[<*>
  <r32-require>
  <r32-provide>
  <r32-run>]
