#lang racket/base

;; What a fit keeps in its model: saved, loaded, damaged and collected.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in json jsexpr->string string->jsexpr)
           (only-in racket/dict in-dict)
           (only-in racket/flonum flsingle)
           (only-in racket/list last make-list)
           rackunit
           (only-in threading ~>)
           (prefix-in foreign: "../foreign.rkt")
           (only-in "../foreign/array-interface.rkt" pinned-buffer-count)
           "../main.rkt"
           "categorical-table.rkt"
           "estimator-data.rkt"
           "fixtures.rkt"
           "refusal.rkt")

  (define key "xgboost-rkt:estimator")

  (test-case "the missing marker of a fit is that of its predictions, also when it is loaded"
    (define plain (xgb-regressor-fit X numbers #:params quiet))
    (define marked (xgb-regressor-fit (mark X -999) numbers #:missing -999 #:params quiet
                                      #:eval-set (list (cons (mark X-test -999) numbers-test))
                                      #:verbose-eval #f))
    (define scored (xgb-regressor-fit X numbers #:params quiet #:verbose-eval #f
                                      #:eval-set (list (cons X-test numbers-test))))
    (check-equal? (booster-eval-history (booster-of marked))
                  (booster-eval-history (booster-of scored)))
    (define expected (xgb-regressor-predict plain X-test))
    (check-equal? (xgb-regressor-predict marked (mark X-test -999)) expected)
    (for ([b (in-list (copies (booster-of marked)))])
      (check-equal? (xgb-regressor-predict (booster->xgb-regressor-result b) (mark X-test -999))
                    expected)))

  (test-case "a loaded classifier has its classes and its best round"
    (define (check-kept kind-classes)
      (define test-labels
        (for/list ([number (in-list numbers-test)] [i (in-naturals)])
          (list-ref kind-classes (modulo (+ i (if (< number 3) 1 0)) 3))))
      (define fitted
        (xgb-classifier-fit X (relabel kind-classes) #:n-estimators 40 #:learning-rate 1
                            #:eval-set (list (cons X-test test-labels))
                            #:early-stopping-rounds 2
                            #:verbose-eval #f))
      (define b (booster-of fitted))
      (check-true (< (add1 (booster-best-iteration b)) (booster-boosted-rounds b)))
      (for ([copy (in-list (copies b))])
        (define loaded (booster->xgb-classifier-result copy))
        (check-equal? (xgb-classifier-result-classes loaded) kind-classes)
        (check-equal? (xgb-classifier-result-n-features-in loaded) 3)
        (check-equal? (booster-best-iteration copy) (booster-best-iteration b))
        (check-equal? (xgb-classifier-predict loaded X-test) (xgb-classifier-predict fitted X-test))
        (check-equal? (xgb-classifier-predict-proba loaded X-test)
                      (xgb-classifier-predict-proba fitted X-test))
        (check-equal? (xgb-classifier-result-feature-importances loaded)
                      (xgb-classifier-result-feature-importances fitted))))
    (for ([kind-classes (in-list (list (list (- (expt 10 30)) 0 (expt 2 64))
                                       '("a\0b" "a\\\"" "é→𝄞")
                                       '(|| |a b| λ)))])
      (check-kept kind-classes)))

  (test-case "a loaded fit has its categories"
    (define table (columns->table toy))
    (define fitted
      (xgb-regressor-fit table toy-labels #:categorical #t #:min-child-weight 0 #:params quiet))
    (for ([copy (in-list (copies (booster-of fitted)))])
      (check-equal? (booster-categories copy) '(("color" "blue" "green" "red")))
      (check-equal? (xgb-regressor-predict (booster->xgb-regressor-result copy) table)
                    (xgb-regressor-predict fitted table))))

  (test-case "a continued model is of the fit's kind, with its classes and missing marker"
    (define codes (relabel '(0 1 2)))
    (define marked (mark X -999))
    (define b (booster-of (xgb-classifier-fit marked labels #:missing -999 #:params quiet)))
    (for ([from (in-list (list* b (booster->model-bytes b) (copies b)))])
      (define continued (train marked #:labels codes #:missing -999.0 #:rounds 4 #:from from))
      (define result (booster->xgb-classifier-result continued))
      (check-equal? (booster-boosted-rounds continued) 10)
      (check-equal? (xgb-classifier-result-classes result) classes)
      (check-equal? (xgb-classifier-predict-proba result (mark X-test -999))
                    (predict continued X-test))))

  (test-case "training goes on from a fit only with its missing marker"
    (define b (booster-of (xgb-regressor-fit X numbers #:params quiet)))
    (define marked (booster-of (xgb-regressor-fit (mark X -999) numbers #:missing -999
                                                  #:params quiet)))
    (define (go-on from data . missing)
      (keyword-apply train (if (null? missing) '() '(#:missing)) missing (list data)
                     #:labels numbers #:from from #:rounds 2))
    (define sentence "#:missing is not the missing marker of the fit that #:from is the model of")
    (refused read train (sentence "booster-delete-attr!" "#:missing: -999" "of the fit: +nan.0" key)
             (go-on b (mark X -999) -999))
    (refused read train (sentence "#:missing: +nan.0" "of the fit: -999.0") (go-on marked X))
    (refused read train (sentence "#:missing: 0") (go-on (booster->model-bytes marked) X 0))
    (check-equal? (booster-boosted-rounds (go-on b X)) 8)
    ;; XGBoost has the marker as a float32.
    (define tenth (booster-of (xgb-regressor-fit X numbers #:missing 0.1 #:params quiet)))
    (check-equal? (booster-boosted-rounds (go-on tenth X (flsingle 0.1))) 8)
    (booster-delete-attr! marked key)
    (define continued (go-on marked X))
    (check-equal? (xgb-regressor-predict (booster->xgb-regressor-result continued) X-test)
                  (predict continued X-test))
    (define from-matrix (train (dmatrix (mark X -999) #:labels numbers #:missing -999)
                               #:from b #:rounds 2))
    (check-equal? (booster-boosted-rounds from-matrix) 8))

  (test-case "a slice is of the fit's kind"
    (define fitted (xgb-classifier-fit X labels #:params quiet))
    (define slice (booster-slice (booster-of fitted) 0 2))
    (check-equal? (xgb-classifier-result-classes (booster->xgb-classifier-result slice)) classes)
    (check-equal? (xgb-classifier-predict-proba (booster->xgb-classifier-result slice) X-test)
                  (predict (booster-of fitted) X-test #:iteration-range '(0 . 2))))

  (test-case "a model of `train` has the classes from 0"
    (define ys (for/list ([label (in-list labels)]) (if (equal? label "low") 0 1)))
    (define binary (train X #:labels ys #:rounds 3 #:objective "binary:logistic"))
    (define result (booster->xgb-classifier-result binary))
    (check-equal? (xgb-classifier-result-classes result) '(0 1))
    (check-equal? (map last (xgb-classifier-predict-proba result X-test)) (predict binary X-test))
    (define several
      (train X #:labels (relabel '(0 1 3)) #:rounds 3
             #:params '((objective . "multi:softprob") (num_class . 4))))
    (define of-several (booster->xgb-classifier-result several))
    (check-equal? (xgb-classifier-result-classes of-several) '(0 1 2 3))
    (check-equal? (xgb-classifier-predict-proba of-several X-test) (predict several X-test)))

  (test-case "a model of `train` that stopped early predicts up to its best round"
    (define (check-best objective labels labels-test make-result predict-rows . groups)
      (define (matrix rows ys sizes)
        (dmatrix rows #:labels ys #:group sizes))
      (define-values (sizes sizes-test)
        (if (null? groups) (values #f #f) (apply values groups)))
      (define b
        (train (matrix X labels sizes)
               #:evals (list (cons "test" (matrix X-test labels-test sizes-test)))
               #:rounds 60 #:eta 1 #:objective objective #:verbosity 0 #:verbose-eval #f
               #:early-stopping-rounds 2))
      (check-false (booster-attr b key))
      (check < (add1 (booster-best-iteration b)) (booster-boosted-rounds b))
      (define best (predict b X-test #:iteration-range 'best))
      (check-not-equal? best (predict b X-test))
      (check-equal? (predict-rows (make-result b) X-test) best))
    (define ((above limit) number)
      (if (> number limit) 1 0))
    (check-best "reg:squarederror" numbers numbers-test
                booster->xgb-regressor-result xgb-regressor-predict)
    (check-best "rank:pairwise" (map (above 3) numbers) (map (above 3) numbers-test)
                booster->xgb-ranker-result xgb-ranker-predict '(40 50) '(15 25)))

  (test-case "a model of `train` is a regressor, whatever its objective but a ranking one"
    (define b (train X #:labels numbers #:rounds 3 #:objective "reg:absoluteerror"))
    (define result (booster->xgb-regressor-result b))
    (check-eq? (xgb-regressor-result-booster result) b)
    (check-equal? (xgb-regressor-result-n-features-in result) 3)
    (check-equal? (xgb-regressor-predict result X-test) (predict b X-test)))

  (define fitted (xgb-classifier-fit X labels #:params quiet))
  (define own-text (booster-attr (booster-of fitted) key))
  (define fields (string->jsexpr own-text))

  (define (with-attribute text)
    (define b (model-bytes->booster (booster->model-bytes (booster-of fitted))))
    (foreign:booster-set-attr! b key text)
    b)

  (define (with-classes values #:type [type "string"])
    (hash-set fields 'classes (hasheq 'type type 'values values)))

  (test-case "the attribute is JSON of ASCII"
    (check-equal? fields
                  (hasheq 'version 1 'kind "classifier" 'missing "+nan.0"
                          'classes (hasheq 'type "string" 'values classes)))
    (define accents (xgb-classifier-fit X (relabel '("à" "é" "λ")) #:params quiet))
    (check-true (regexp-match? #px"^[ -~]*$" (booster-attr (booster-of accents) key)))
    (define again (booster->xgb-classifier-result (with-attribute own-text)))
    (check-equal? (xgb-classifier-result-classes again) classes))

  (define damaged-fields
    (list (cons "no version" (hash-remove fields 'version))
          (cons "version 2" (hash-set fields 'version 2))
          (cons "no kind" (hash-remove fields 'kind))
          (cons "a kind that is no text" (hash-set fields 'kind 1))
          (cons "no missing marker" (hash-remove fields 'missing))
          (cons "a marker that is no number" (hash-set fields 'missing "none"))
          (cons "a marker that is no text" (hash-set fields 'missing 0.5))
          (cons "a complex marker" (hash-set fields 'missing "1+2i"))
          (cons "an inexact marker with a #" (hash-set fields 'missing "#i1/2"))
          (cons "a marker with a digit that is a #" (hash-set fields 'missing "1#.0"))
          (cons "no classes" (hash-remove fields 'classes))
          (cons "classes that are a list" (hash-set fields 'classes classes))
          (cons "unsorted classes" (with-classes '("low" "high" "mid")))
          (cons "repeated classes" (with-classes '("high" "high" "mid")))
          (cons "one class" (with-classes '("high")))
          (cons "too few classes" (with-classes '("high" "low")))
          (cons "too many classes" (with-classes '("a" "b" "c" "d")))
          (cons "classes of two kinds" (with-classes '("high" "low" 3)))
          (cons "classes of floats" (with-classes #:type "integer" '(0.5 1.5 2.5)))
          (cons "classes of another type" (with-classes #:type "integer" classes))
          (cons "integers as symbols" (with-classes #:type "symbol" '(0 1 2)))
          (cons "an unknown type" (with-classes #:type "float" classes))
          (cons "an unknown kind" (hash-set fields 'kind "classifiers"))
          (cons "a regressor with classes" (hash-set fields 'kind "regressor"))
          (cons "a ranker with classes" (hash-set fields 'kind "ranker"))
          (cons "a regressor with classes that are no classes"
                (~> fields (hash-set 'kind "regressor") (hash-set 'classes 5)))
          (list "a list" 1)))

  ;; What is wrong only for a model of three classes.
  (define model-damage '("too few classes" "too many classes"))

  (define damaged-texts
    (list (cons "nothing" "")
          (cons "no JSON" "classifier")
          (cons "JSON that is cut" (substring own-text 0 (sub1 (string-length own-text))))
          (cons "JSON that is cut in an escape" "{\"kind\":\"\\u00")
          (cons "two values" (string-append own-text " 1"))))

  (test-case "a damaged attribute is refused"
    (for ([(damage value)
           (in-dict (append damaged-texts
                            (for/list ([(damage value) (in-dict damaged-fields)])
                              (cons damage (jsexpr->string value)))))])
      (with-check-info (['damage damage])
        (define b (with-attribute value))
        (define sentence "the model's estimator attribute is damaged")
        (refused read booster->xgb-classifier-result (sentence "attribute: ")
                 (booster->xgb-classifier-result b))
        (unless (member damage model-damage)
          (refused read booster->xgb-regressor-result (sentence "attribute: ")
                   (booster->xgb-regressor-result b))))))

  (define (within seconds thunk)
    (define finished (thread thunk))
    (begin0 (sync/timeout seconds finished)
            (kill-thread finished)))

  (test-case "a marker does not make a number of a billion digits"
    (for ([marker (in-list '("#e1e999999999" "1e999999999" "-1.5e-999999999" "1/3e999999999"
                                             "#e1/3e-999999999"))])
      (define b (with-attribute (jsexpr->string (hash-set fields 'missing marker))))
      (define (read-model)
        (with-handlers ([exn:fail:contract? void])
          (booster->xgb-classifier-result b)))
      (with-check-info (['marker marker])
        (check-not-false (within 20 read-model)))))

  (test-case "every marker of a fit is read again"
    (for ([marker (in-list '(+nan.0 +inf.0 -inf.0 0 -0.0 -999 1/3 1e-7 -1.5e300 5e-324 1e21))])
      (define b
        (booster-of (xgb-regressor-fit X numbers #:missing marker #:n-estimators 1
                                       #:params '((verbosity . 0)))))
      (with-check-info (['marker marker])
        (check-pred xgb-regressor-result? (booster->xgb-regressor-result b)))))

  (test-case "a best round that the model does not have is refused"
    (define short (xgb-regressor-fit X numbers #:n-estimators 5))
    (booster-set-attr! (booster-of short) "best_iteration" "5")
    (refused read xgb-regressor-predict
             ("iteration range (0, 6)" "past the last of 5 boosted rounds")
             (xgb-regressor-predict short X-test)))

  (test-case "a program cannot set the attribute, and may delete it"
    (define b (with-attribute own-text))
    (for ([own-key (in-list (list key (string-append key "\0more")))])
      (check-exn #rx"^booster-set-attr!: contract violation"
                 (lambda () (booster-set-attr! b own-key "{}"))))
    (check-equal? (booster-attr b key) own-text)
    (booster-set-attr! b (string-append key "s") "note")
    (booster-delete-attr! b key)
    (check-equal? (xgb-classifier-result-classes (booster->xgb-classifier-result b)) '(0 1 2)))

  (define (collect!)
    (for ([_ (in-range 3)])
      (collect-garbage)))

  (test-case "fits that are dropped give back their memory"
    (define rows (for*/list ([_ (in-range 40)] [row (in-list X)]) row))
    (define grades (for/list ([_ (in-list rows)] [i (in-naturals)]) (modulo i 3)))
    (define sizes (make-list 40 (length X)))
    (define (cycle)
      (define result
        (xgb-ranker-fit rows grades #:group sizes #:n-estimators 20
                        #:eval-set (list (cons rows grades))
                        #:eval-group (list sizes)
                        #:verbose-eval #f))
      (xgb-ranker-predict result X-test)
      (make-weak-box (booster-of result)))
    (for ([_ (in-range 10)])
      (cycle))
    (collect!)
    (define buffers (pinned-buffer-count))
    (define memory (process-memory "VmRSS:"))
    (define boosters (for/list ([_ (in-range 60)]) (cycle)))
    (collect!)
    (check-equal? (filter weak-box-value boosters) '())
    (check-equal? (pinned-buffer-count) buffers)
    (when memory
      (check < (- (process-memory "VmRSS:") memory) (* 30 1024)))))
