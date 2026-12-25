#lang racket/base

;; Categorical columns of tables: their codes, the categories that a model keeps, and
;; the results of Python XGBoost.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           (only-in polars dataframe head polars-null series [tail df-tail])
           (only-in racket/dict dict-ref dict-remove in-dict)
           (only-in racket/list first last make-list range second shuffle)
           rackunit
           (only-in threading ~>)
           (only-in "../foreign.rkt" [booster-set-attr! foreign-set-attr!])
           "../main.rkt"
           "categorical-table.rkt"
           "fixtures.rkt"
           "python-fixture.rkt")

  (struct python (name fixture model))

  (define (columns-of p field)
    (fixture-ref (python-fixture p) field))

  (define (fit-python name)
    (define fixture (read-categorical-fixture name))
    (python name
            fixture
            (train (columns->table (fixture-ref fixture 'train))
                   #:labels (fixture-ref fixture 'labels)
                   #:categorical (map car (fixture-ref fixture 'categories))
                   #:params (cons '(verbosity . 0) (fixture-params fixture))
                   #:rounds (fixture-value fixture 'rounds))))

  (define models (map fit-python categorical-fixture-names))
  (define toy-model (fit (columns->table toy) #:categorical #t))

  (define (check-python p field predictions)
    (check-false (python-difference (format "~a ~a" (python-name p) field)
                                    (columns-of p field)
                                    predictions)))

  (test-case "a table with text, integer categories and numbers predicts as in pandas"
    (check-equal? categorical-fixture-names '("mixed" "onehot"))
    (for ([p (in-list models)])
      (define model (python-model p))
      (define test (columns->table (columns-of p 'test)))
      (check-equal? (fixture-value (python-fixture p) 'xgboost) (xgboost-version))
      (check-equal? (booster-categories model) (columns-of p 'categories))
      (for ([X (in-list (list test (dmatrix test #:categorical (booster-categories model))))])
        (check-python p 'predictions (predict model X)))
      (check-python p 'predictions (inplace-predict model test))))

  (define text-dtypes '(string categorical enum))

  (test-case "text predicts the same from a table and from Polars columns of each type"
    (for ([p (in-list models)])
      (define fixture (python-fixture p))
      (define table-model (python-model p))
      (define categories (booster-categories table-model))
      (define expected (predict table-model (columns->table (columns-of p 'test))))
      (define (dataframes field)
        (for/list ([dtype (in-list text-dtypes)])
          (columns->dataframe (columns-of p field) dtype)))
      (define (fit-frame df categorical)
        (train df
               #:labels (fixture-ref fixture 'labels)
               #:categorical categorical
               #:params (cons '(verbosity . 0) (fixture-params fixture))
               #:rounds (fixture-value fixture 'rounds)))
      (for* ([(dtype df) (in-parallel text-dtypes (dataframes 'train))]
             [categorical (in-list (if (eq? dtype 'enum)
                                       (list categories)
                                       (list categories (map car categories))))])
        (with-check-info (['dtype dtype] ['categorical categorical])
          (define model (fit-frame df categorical))
          (check-equal? (booster-categories model) categories)
          (for ([X (in-list (cons (columns->table (columns-of p 'test)) (dataframes 'test)))])
            (check-equal? (predict model X) expected)
            (check-equal? (inplace-predict model X) expected))))
      (for ([df (in-list (dataframes 'unseen))])
        (check-exn #rx"column: \"color\".*values: '\\(\"mauve\" \"Red\"\\)"
                   (lambda () (predict table-model df)))
        (check-python p 'unseen-as-missing
                      (predict table-model df #:unseen-category 'missing)))))

  (test-case "an enum has its own order and unused categories, a categorical only its values"
    (define cells '("low" "high" "low"))
    (define (categories-of dtype [more '()])
      (define s (series (append more cells) #:name "level" #:dtype dtype))
      (define df (df-tail (dataframe (list s)) 3))
      (values (dmatrix-categories (dmatrix df #:categorical #t))
              (dmatrix->list (dmatrix df #:categorical #t))))
    (define-values (enum-categories enum-codes) (categories-of '(enum low mid high)))
    (check-equal? enum-categories '(("level" "low" "mid" "high")))
    (check-equal? enum-codes '((0.0) (2.0) (0.0)))
    (define-values (own-categories own-codes) (categories-of 'categorical '("mid" "off")))
    (check-equal? own-categories '(("level" "high" "low")))
    (check-equal? own-codes '((1.0) (0.0) (1.0))))

  (test-case "an enum without values has its categories, a column of nulls has none"
    (define nulls (list polars-null polars-null))
    (define df
      (dataframe (list (series nulls #:name "e" #:dtype '(enum b a))
                       (series nulls #:name "s" #:dtype 'string)
                       (series nulls #:name "c" #:dtype 'categorical))))
    (define dm (dmatrix df #:categorical #t))
    (check-equal? (dmatrix-categories dm) '(("e" "b" "a") ("s") ("c")))
    (check-equal? (dmatrix->list dm) (make-list 2 (make-list 3 +nan.0)))
    (check-equal? (dmatrix-categories (dmatrix (head df 0) #:categorical #t))
                  '(("e" "b" "a") ("s") ("c"))))

  (test-case "a category that the model has not seen is an error, or missing"
    (for ([p (in-list models)])
      (define model (python-model p))
      (define unseen (columns->table (columns-of p 'unseen)))
      (define patterns #rx"column: \"color\".*values: '\\(\"mauve\" \"Red\"\\)")
      (for ([predict (in-list (list predict inplace-predict))])
        (check-exn patterns (lambda () (predict model unseen)))
        (check-python p 'unseen-as-missing (predict model unseen #:unseen-category 'missing)))
      (define categories (booster-categories model))
      (check-exn patterns (lambda () (dmatrix unseen #:categorical categories)))
      (check-python p 'unseen-as-missing
                    (predict model (dmatrix unseen #:categorical categories
                                            #:unseen-category 'missing)))))

  (test-case "an unseen category is a missing cell, not the next code"
    (define (predicted cell)
      (predict toy-model (columns->table `(("color" ,cell) ("size" 1.0)))
               #:unseen-category 'missing))
    (define next (predict toy-model '((3 1.0)) #:validate-features? #f))
    (check-equal? (predicted "mauve") (predicted +nan.0))
    (check-not-equal? (predicted "mauve") next))

  (test-case "at most five unseen values are shown"
    (define many (for/list ([i (in-range 7)]) (format "c~a" i)))
    (check-exn #rx"values: '\\(\"c0\" \"c1\" \"c2\" \"c3\" \"c4\" \\.\\.\\.\\)"
               (lambda ()
                 (predict toy-model
                          (columns->table `(("color" ,@many) ("size" ,@(make-list 7 1.0))))))))

  (test-case "the predictions of rows do not depend on which others are there"
    (for ([p (in-list models)])
      (define model (python-model p))
      (define columns (columns-of p 'test))
      (define all (predict model (columns->table columns)))
      (define rows (range (length all)))
      (define orders
        (parameterize ([current-pseudo-random-generator
                        (vector->pseudo-random-generator (vector 1 2 3 4 5 6))])
          (append (map list rows)
                  (for/list ([size (in-list '(2 5 12 12))])
                    (for/list ([i (in-list (shuffle rows))] [_ (in-range size)]) i)))))
      (for ([order (in-list orders)])
        (check-equal? (predict model (columns->table (select-rows columns order)))
                      (for/list ([i (in-list order)]) (list-ref all i))))))

  (test-case "text is what codes given by hand are"
    (for ([p (in-list models)])
      (define model (python-model p))
      (define categories (booster-categories model))
      (define (coded field)
        (columns->codes (columns-of p field) categories))
      (define by-hand
        (train (dmatrix (coded 'train)
                        #:labels (columns-of p 'labels)
                        #:feature-types (booster-feature-types model))
               #:params (cons '(verbosity . 0) (fixture-params (python-fixture p)))
               #:rounds (booster-boosted-rounds model)))
      (check-equal? (booster-categories by-hand) '())
      (check-equal? (dmatrix->list (dmatrix (columns->table (columns-of p 'train))
                                            #:categorical categories))
                    (dmatrix->list (dmatrix (coded 'train))))
      (define expected (predict model (columns->table (columns-of p 'test))))
      (check-equal? (predict by-hand (coded 'test)) expected)
      (check-equal? (predict model (coded 'test) #:validate-features? #f) expected)))

  (test-case "categories are in the order of their code points, numbers, or as given"
    (define X (dataset-table '("t" "n" "x") '(("b" "é" "B" "" "𝒳" "a") (10 9 -1 10 9 100)
                                                                       (1 2 3 4 5 6))))
    (define texts '("" "B" "a" "b" "é" "𝒳"))
    (define (categories-of categorical)
      (dmatrix-categories (dmatrix X #:categorical categorical)))
    (check-equal? (categories-of #t) `(("t" ,@texts)))
    (check-equal? (categories-of '(n t)) `(("t" ,@texts) ("n" -1 9 10 100)))
    (define given `(("n" 100 10 9 -1 5) ("t" "z" ,@(reverse texts))))
    (check-equal? (categories-of given) (reverse given))
    (define dm (dmatrix X #:categorical given))
    (check-equal? (dmatrix-feature-types dm) '("c" "c" "int"))
    (check-equal? (map first (dmatrix->list dm)) '(3.0 2.0 5.0 6.0 1.0 4.0))
    (check-equal? (map second (dmatrix->list dm)) '(1.0 2.0 3.0 1.0 2.0 0.0)))

  (test-case "without a request nothing is categorical"
    (define X (dataset-table '("n" "x") '((1 2 3) (1.0 2.0 3.0))))
    (for ([categorical (in-list '(#f () #t))])
      (define dm (dmatrix X #:categorical categorical))
      (check-equal? (dmatrix-categories dm) '())
      (check-equal? (dmatrix-feature-types dm) '("int" "float")))
    (check-equal? (dmatrix-categories (dmatrix '((1 2)) #:categorical '())) '()))

  (test-case "a column without values has no categories"
    (define empty (columns->table `(("color" ,@(make-list 12 +nan.0)) ("size" ,@sizes))))
    (check-equal? (dmatrix-feature-types (dmatrix empty #:categorical #t)) '("float" "float"))
    (define model (fit empty #:categorical '("color")))
    (check-equal? (booster-categories model) '(("color")))
    (check-equal? (length (predict model empty)) 12)
    (check-exn #rx"values: '\\(\"red\"\\)"
               (lambda () (predict model (columns->table '(("color" "red") ("size" 1.0))))))
    (check-equal? (length (predict toy-model empty)) 12)
    (define no-rows (dmatrix (dataset-table '("color" "size") '(() ()))
                             #:categorical (booster-categories toy-model)))
    (check-equal? (predict toy-model no-rows) '()))

  (define (copies model dir)
    (define (saved file)
      (define path (build-path dir file))
      (save-model model path)
      (load-model path))
    (list (cons "JSON file" (saved "m.json"))
          (cons "UBJSON file" (saved "m.ubj"))
          (cons "JSON bytes"
                (model-bytes->booster (booster->model-bytes model #:format "json")))
          (cons "UBJSON bytes" (model-bytes->booster (booster->model-bytes model)))
          (cons "snapshot" (bytes->booster (booster->bytes model)))
          (cons "slice" (booster-slice model 0 (booster-boosted-rounds model)))))

  (test-case "the categories are kept in every copy of a model"
    (define odd '("a\0b" "\"\\" "é𝒳" "\n" "" " "))
    (define strange (dataset-table '("s") (list odd)))
    (for ([(model test)
           (in-dict (cons (cons (fit strange #:labels '(1 2 3 4 5 6) #:categorical #t) strange)
                          (for/list ([p (in-list models)])
                            (cons (python-model p) (columns->table (columns-of p 'test))))))])
      (define predictions (predict model test))
      (define categories (booster-categories model))
      (call-with-temporary-directory
       (lambda (dir)
         (for ([(form copy) (in-dict (copies model dir))])
           (with-check-info (['form form])
             (check-equal? (booster-categories copy) categories)
             (check-equal? (predict copy test) predictions)
             (booster-reset! copy)
             (check-equal? (booster-categories copy) categories)
             (check-equal? (predict copy test) predictions))))))
    (check-equal? (booster-categories (fit strange #:labels '(1 2 3 4 5 6) #:categorical #t))
                  `(("s" "" "\n" " " "\"\\" "a\0b" "é𝒳")))
    (check-regexp-match #px"^[ -~]*$" (booster-attr (python-model (first models))
                                                    "xgboost-rkt:categories"))
    (check-equal? (booster-attr toy-model "xgboost-rkt:categories")
                  "{\"categories\":[[0,[\"blue\",\"green\",\"red\"]]],\"version\":1}"))

  (test-case "categories do not change with the strings that they were given as"
    (define given (map string-copy '("blue" "green" "red")))
    (define X (columns->table toy))
    (define categorical (list (cons "color" given)))
    (define dm (dmatrix X #:labels toy-labels #:categorical categorical))
    (define model (fit X #:categorical categorical))
    (define expected (predict model X))
    (for ([s (in-list given)] [letter (in-string "rbg")])
      (string-fill! s letter))
    (check-equal? (dmatrix-categories dm) '(("color" "blue" "green" "red")))
    (check-equal? (predict model dm) expected)
    (check-equal? (predict (fit dm) X) expected)
    (for* ([own (in-list (list dm model))]
           [s (in-list (dict-ref (if (dmatrix? own) (dmatrix-categories own) (booster-categories own))
                                 "color"))])
      (check-true (immutable? s))))

  (test-case "the categories of a feature that was renamed go to its column"
    (define X (columns->table toy))
    (define model
      (fit (dmatrix X #:labels toy-labels #:categorical #t #:feature-names '("paint" "size"))))
    (define categories (booster-categories model))
    (check-exn #rx"X has no column named \"paint\"" (lambda () (dmatrix X #:categorical categories)))
    (define renamed (list (cons "color" (dict-ref categories "paint"))))
    (check-equal? (predict model (dmatrix X #:categorical renamed
                                          #:feature-names '("paint" "size")))
                  (predict toy-model X)))

  (test-case "a slice of a DMatrix keeps the categories, a saved one its types only"
    (define dm (dmatrix (columns->table toy) #:labels toy-labels #:categorical #t))
    (define slice (dmatrix-slice dm '(1 0)))
    (check-equal? (dmatrix-categories dm) '(("color" "blue" "green" "red")))
    (check-equal? (dmatrix-categories slice) (dmatrix-categories dm))
    (define all (predict toy-model dm))
    (check-equal? (predict toy-model slice) (list (second all) (first all)))
    (check-equal? (~> slice (dmatrix-slice '(1)) dmatrix-categories) (dmatrix-categories dm))
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "toy.buffer"))
       (dmatrix-save-binary! dm file)
       (define loaded (uri->dmatrix file))
       (check-equal? (dmatrix-categories loaded) '())
       (check-equal? (dmatrix-feature-types loaded) '("c" "float")))))

  (test-case "#:missing is about numbers, not codes or integer categories"
    (define X (dataset-table '("n" "size" "color" "i")
                             (list '(0 5 0 7) '(0.0 1.0 2.0 +nan.0)
                                   (list "a" "b" dataset-missing "a") '(3 0 0 4))))
    (define categorical '(("n" 0 5 7) ("color" "a" "b")))
    (define expected
      '((0.0 +nan.0 0.0 3.0) (1.0 1.0 1.0 +nan.0) (0.0 2.0 +nan.0 +nan.0) (2.0 +nan.0 0.0 4.0)))
    (check-equal? (dmatrix->list (dmatrix X #:missing 0 #:categorical categorical)) expected)
    (define marked (fit X #:labels '(1 2 3 4) #:categorical categorical))
    (for ([predict (in-list (list predict inplace-predict))])
      (check-equal? (predict marked X #:missing 0)
                    (predict marked expected #:validate-features? #f)))
    (check-equal? (dmatrix->list (dmatrix (dataset-table '("t" "x") '(("a" "b") (-1.0 2.0)))
                                          #:missing -1 #:categorical #t))
                  '((0.0 +nan.0) (1.0 2.0))))

  (test-case "a missing value in the training data is not needed for a missing cell"
    (check-equal? (length (predict (python-model (last models))
                                   (columns->table '(("color" +nan.0) ("shape" "cone")))))
                  1))

  (test-case "a damaged attribute is an error, never a prediction"
    (define X (columns->table toy))
    (define rows (columns->codes toy (booster-categories toy-model)))
    (define dm (dmatrix X #:categorical #t))
    (define numbers (fit (columns->table (dict-remove toy "color"))))
    (define (check-damaged model text . data)
      (define damaged (booster-slice model 0 0))
      (foreign-set-attr! damaged "xgboost-rkt:categories" text)
      (define pattern
        (regexp (string-append "^[a-z-]+: the model's attribute xgboost-rkt:categories "
                               "(is not one that|has ).*value: ")))
      (with-check-info (['text text])
        (check-exn pattern (lambda () (booster-categories damaged)))
        (for* ([X (in-list data)] [validate? (in-list '(#t #f))])
          (check-exn pattern (lambda () (predict damaged X #:validate-features? validate?)))
          (unless (dmatrix? X)
            (check-exn pattern (lambda ()
                                 (inplace-predict damaged X #:validate-features? validate?)))))))
    (for ([text (in-list '("" "null" "[]" "{\"version\":1" "{\"version\":1}"
                           "{\"version\":2,\"categories\":[[0,[\"a\"]]]}"
                           "{\"version\":1,\"categories\":[[0,[\"a\",\"a\"]]]}"
                           "{\"version\":1,\"categories\":[[0,[\"a\",1]]]}"
                           "{\"version\":1,\"categories\":[[0,[\"a\",~]]]}"
                           "{\"version\":1,\"categories\":[[0,[\"a\\u00"
                           "{\"version\":1,\"categories\":[[0,[1.5]]]}"
                           "{\"version\":1,\"categories\":[[0]]}"
                           "{\"version\":1,\"categories\":[[-1,[\"a\"]]]}"
                           "{\"version\":1,\"categories\":[[0,[\"a\"]],[0,[\"a\"]]]}"
                           "{\"version\":1,\"categories\":[[1,[\"a\"]]]}"
                           "{\"version\":1,\"categories\":[[7,[\"a\"]]]}"
                           "{\"version\":1,\"categories\":[[0,[\"a\"]]]} []"))])
      (check-damaged toy-model text X rows dm))
    (check-damaged numbers "{\"version\":1,\"categories\":[[0,[\"a\"]]]}" '((1.0)) (dmatrix '((1.0)))))

  (test-case "the examples of the reference"
    (define cars
      (dataset-table '("price" "color" "doors") '((9.5 7.0 8.0) ("red" "blue" "red") (3 5 5))))
    (define (cars-by categorical)
      (dmatrix cars #:labels "price" #:categorical categorical))
    (check-equal? (dmatrix-categories (cars-by #t)) '(("color" "blue" "red")))
    (check-equal? (dmatrix-categories (cars-by '("color" "doors")))
                  '(("color" "blue" "red") ("doors" 3 5)))
    (define three '(("color" "red" "green" "blue")))
    (check-equal? (dmatrix-categories (cars-by three)) three)
    (define codes (dmatrix '((9.5 0) (7.0 2)) #:feature-types '("float" "c")))
    (check-equal? (dmatrix-categories codes) '())
    (define test-cars (dataset-table '("color" "doors") '(("blue" "red") (3 3))))
    (define model
      (train cars #:labels "price" #:categorical three #:rounds 1 #:verbosity 0))
    (define coded (dmatrix test-cars #:categorical (booster-categories model)))
    (check-equal? (dmatrix->list coded) '((2.0 3.0) (0.0 3.0)))
    (check-equal? (predict model coded) (predict model test-cars)))

  (test-case "the examples of the guide"
    (define (houses cities #:zip [zips (make-list 4 5003)])
      (dataframe (list (series cities #:name "city")
                       (series zips #:name "zip")
                       (series '(80 95 60 70) #:name "area"))))
    (define prices '(5.0 9.0 4.0 7.5))
    (define cities '("Bergen" "Oslo" "Bergen" "Oslo"))
    (define (fit categorical [params '()])
      (train (houses cities #:zip '(5003 150 5003 151)) #:labels prices #:categorical categorical
             #:params params #:verbosity 0))
    (define priced (fit #t))
    (check-equal? (booster-categories priced) '(("city" "Bergen" "Oslo")))
    (check-equal? (booster-categories (fit '("city" "zip")))
                  '(("city" "Bergen" "Oslo") ("zip" 150 151 5003)))
    (check-equal? (length (predict priced (houses cities))) 4)
    (define elsewhere (houses '("Oslo" "Bodø" "Oslo" "Oslo")))
    (check-exn #rx"values: '\\(\"Bodø\"\\)" (lambda () (predict priced elsewhere)))
    (check-equal? (length (predict priced elsewhere #:unseen-category 'missing)) 4)
    (define config (booster-config (fit #t '((max-cat-to-onehot . 8) (max-cat-threshold . 32)))))
    (check-regexp-match "\"max_cat_to_onehot\":\"8\"" config)
    (check-regexp-match "\"max_cat_threshold\":\"32\"" config))

  (test-case "names are those of the features now, or their numbers"
    (define dm (dmatrix (columns->table toy) #:categorical #t #:feature-names '("a" "b")))
    (check-equal? (dmatrix-categories dm) '(("a" "blue" "green" "red")))
    (dmatrix-set-feature-names! dm '())
    (check-equal? (dmatrix-categories dm) '(("f0" "blue" "green" "red")))
    (dmatrix-set-label! dm toy-labels)
    (check-equal? (booster-categories (fit dm)) '(("f0" "blue" "green" "red"))))

  (test-case "#:categorical and #:labels name columns in one call"
    (define X (columns->table `(,@toy ("y" ,@toy-labels))))
    (define model (train X #:labels "y" #:categorical #t #:rounds 1 #:verbosity 0))
    (check-equal? (booster-feature-names model) '("color" "size"))
    (check-equal? (map car (booster-categories model)) '("color"))
    (check-equal? (predict model X #:columns '("color" "size"))
                  (predict model (columns->table toy)))))
