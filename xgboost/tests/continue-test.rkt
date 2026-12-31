#lang racket/base

;; Training that continues from a model.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in json jsexpr->string)
           (only-in racket/dict dict-keys dict-ref dict-set in-dict)
           (only-in racket/list drop first)
           (only-in racket/port with-output-to-string)
           (only-in racket/string string-split)
           rackunit
           (only-in threading ~>)
           (only-in "../foreign/raw.rkt" xgb-booster-set-params/raw)
           "../main.rkt"
           "fixtures.rkt"
           "python-fixture.rkt"
           "regression-fit.rkt")

  (define (model-sources model dir)
    (define (saved name)
      (define file (build-path dir name))
      (save-model model file)
      file)
    (list (cons "a booster" model)
          (cons "a JSON file" (saved "model.json"))
          (cons "a UBJSON file" (path->string (saved "model.ubj")))
          (cons "JSON bytes" (booster->model-bytes model #:format "json"))
          (cons "UBJSON bytes" (booster->model-bytes model))))

  (define (check-continues name objective-fn)
    (define fixture (read-fixture name))
    (define evals (fixture->evals fixture))
    (define (fit rounds from)
      (train (dict-ref evals "train")
             #:params (fixture-params fixture)
             #:evals evals
             #:rounds rounds
             #:objective-fn objective-fn
             #:from from
             #:verbose-eval #f))
    (define whole (fit 12 #f))
    (define half (fit 6 #f))
    (define snapshot (booster->bytes half))
    (call-with-temporary-directory
     (lambda (dir)
       (for ([(source from) (in-dict (model-sources half dir))])
         (with-check-info (['fixture name] ['source source] ['objective-fn objective-fn])
           (define continued (fit 6 from))
           (check-equal? (booster-boosted-rounds continued) 12)
           (check-same-model continued whole)
           (check-equal? (predict continued (dict-ref evals "eval"))
                         (predict whole (dict-ref evals "eval")))
           (check-equal? (booster-eval-history continued)
                         (map-scores (lambda (scores) (drop scores 6))
                                     (booster-eval-history whole)))))))
    (check-equal? (booster-boosted-rounds half) 6)
    (check-equal? (booster->bytes half) snapshot))

  (test-case "6 rounds and 6 more are 12, and the first model does not change"
    (for ([name (in-list fixture-names)])
      (check-continues name #f))
    (check-continues "binary" logistic-loss))

  (test-case "a file does without the parameters, a booster has them"
    (define half (fit #:rounds 2))
    (define (continue from)
      (train dtrain #:rounds 2 #:evals evals #:from from #:verbose-eval #f #:verbosity 0))
    (check-same-model (continue half) (fit #:rounds 4))
    (check-equal? (~> half continue booster-eval-history (dict-ref "eval") dict-keys)
                  '("mae" "rmse"))
    (define from-bytes (continue (booster->model-bytes half)))
    (check-not-equal? (predict from-bytes deval) (predict (fit #:rounds 4) deval))
    (check-equal? (~> from-bytes booster-eval-history (dict-ref "eval") dict-keys) '("rmse")))

  (test-case "new parameters apply to the new rounds, and new metrics come after the old"
    (define half (fit #:rounds 2))
    (define continued (train dtrain #:rounds 1 #:evals evals #:from half #:max-depth 1 #:verbosity 0
                             #:eval-metric '("mape" "mae") #:verbose-eval #f))
    (define (leaves tree)
      (~> (regexp-match* #rx"leaf=" tree) length))
    (check-equal? (map leaves (booster-dump continued))
                  (append (map leaves (booster-dump half)) '(2)))
    (check-equal? (~> continued booster-eval-history (dict-ref "eval") dict-keys)
                  '("mae" "rmse" "mape")))

  (test-case "with no more rounds the model is a copy"
    (define half (fit #:rounds 2))
    (define copy (fit #:rounds 0 #:from half))
    (check-false (eq? copy half))
    (check-same-model copy half)
    (check-equal? (booster-eval-history copy) '())
    (check-equal? (booster-cache copy) (list dtrain dtrain deval)))

  (test-case "a file is found from the current directory"
    (define half (fit #:rounds 2))
    (call-with-temporary-directory
     (lambda (dir)
       (parameterize ([current-directory dir])
         (save-model half "half.ubj")
         (check-true (file-exists? (build-path dir "half.ubj")))
         (check-same-model (load-model "half.ubj") half)
         (check-same-model (fit #:rounds 2 #:from "half.ubj") (fit #:rounds 4))))))

  (test-case "the trees of a model can be refreshed on other data"
    (define half (fit #:rounds 2))
    (define refreshed
      (train deval #:rounds 2 #:from half
             #:params '((process_type . "update") (updater . "refresh") (verbosity . 0))))
    (check-equal? (booster-boosted-rounds refreshed) 2)
    (check-not-equal? (predict refreshed deval) (predict half deval)))

  ;; Python can continue a model with another number of outputs, and so could 0.4.
  (test-case "a model that was continued with more outputs loads, predicts and goes on"
    (define classes (dmatrix '((1.0) (2.0) (3.0)) #:labels '(0 1 2)))
    (define quiet '((min_child_weight . 0) (verbosity . 0)))
    (define (fit-classes from . params)
      (train classes #:rounds 2 #:from from #:params (append params quiet)))
    (define grown (model-bytes->booster (booster->model-bytes (fit-classes #f))))
    (define three-classes
      '(("objective" "multi:softprob") ("num_class" "3") ("base_score" "0.5")))
    (check-equal? (xgb-booster-set-params/raw grown (jsexpr->string (hasheq 'params three-classes)))
                  0)
    (define continued (fit-classes grown))
    (define (trees b)
      (~> b booster-dump length))
    (for ([source (in-list (list (booster->model-bytes continued)
                                 (booster->model-bytes continued #:format "json")))])
      (define loaded (model-bytes->booster source))
      (check-equal? (predict loaded classes) (predict continued classes))
      (check-equal? (trees loaded) 8)
      (for ([contributions (in-list (predict loaded classes #:output 'approx-contribs))]
            [margins (in-list (predict loaded classes #:output 'margin))]
            #:when #t
            [contribution (in-list contributions)]
            [margin (in-list margins)])
        (check-within (apply + contribution) margin 1e-5))
      (check-equal? (trees (fit-classes loaded '(max_bin . 16) '(tree_method . "hist"))) 14))
    ;; An update takes three trees a round, and the first two rounds have one each.
    (check-exn (lambda (e)
                 (and (exn:fail:contract? e)
                      (regexp-match? #rx"it has 8 trees, but an iteration has 3" (exn-message e))))
               (lambda ()
                 (fit-classes continued '(process_type . "update") '(updater . "refresh")))))

  (test-case "the best round counts the earlier rounds"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 3))
    (define best (booster-best-iteration stopped))
    (define rounds (booster-boosted-rounds stopped))
    (define continued (fit #:rounds 2 #:from stopped))
    (check-equal? (booster-best-iteration continued) best)
    (check-eqv? (booster-best-score continued) (booster-best-score stopped))
    ;; The first new round is the best so far, though an earlier one was better.
    (define again (fit #:rounds 200 #:from stopped #:early-stopping-rounds 1))
    (define again-best (booster-best-iteration again))
    (define scores (scores-of again "eval" "rmse"))
    (check-true (>= again-best rounds))
    (check-equal? (booster-boosted-rounds again) (+ rounds (length scores)))
    (check-eqv? (booster-best-score again) (list-ref scores (- again-best rounds)))
    (check-equal? (predict again deval #:iteration-range 'best)
                  (predict (booster-slice again 0 (add1 again-best)) deval)))

  (test-case "rounds are counted from 0, and printed so"
    (define half (fit #:rounds 2))
    (define rounds '())
    (define (note-round! _model round _scores)
      (set! rounds (cons round rounds)))
    (define lines
      (~> (with-output-to-string
            (lambda ()
              (fit #:rounds 3 #:from half #:verbose-eval #t
                   #:callbacks (list (training-callback #:after-iteration note-round!)))))
          (string-split "\n")))
    (check-equal? (reverse rounds) '(0 1 2))
    (check-equal? (for/list ([line (in-list lines)]) (first (string-split line "\t")))
                  '("[0]" "[1]" "[2]")))

  (test-case "a model without feature names takes them from the data, and keeps its own"
    (define rows (for/list ([i (in-range 20)]) (list (modulo (* i 7) 20) (modulo i 3))))
    (define labels (map first rows))
    (define unnamed (train rows #:labels labels #:rounds 1 #:verbosity 0))
    (define named (dmatrix rows #:labels labels #:feature-names '("a" "b")))
    (define continued (train named #:rounds 1 #:from unnamed #:verbosity 0))
    (check-equal? (booster-feature-names continued) '("a" "b"))
    (check-equal? (booster-feature-names unnamed) '())
    (define from-bytes
      (train named #:rounds 1 #:from (booster->model-bytes continued) #:verbosity 0))
    (check-equal? (booster-feature-names from-bytes) '("a" "b"))
    (check-equal? (booster-boosted-rounds from-bytes) 3))

  (test-case "a snapshot trains on as the first booster would, with the rows that it samples"
    (define (in-one-or-two-parts params)
      (define restored (~> (fit #:rounds 3 #:params params) booster->bytes bytes->booster))
      (map (lambda (model) (predict model deval))
           (list (fit #:rounds 6 #:params params) (fit #:rounds 3 #:from restored #:params '()))))
    (for ([params (in-list (list params (dict-set params 'subsample 0.5)))])
      (check-true (apply equal? (in-one-or-two-parts params)))))

  (test-case "a gblinear model continues, and 'best is its last round only"
    (define linear '((booster . "gblinear") (updater . "coord_descent") (verbosity . 0)))
    (define half (fit #:rounds 3 #:params linear))
    (define continued
      (fit #:rounds 3 #:from half #:params linear #:early-stopping-rounds 3))
    (check-equal? (booster-boosted-rounds continued) 6)
    (check-equal? (predict continued deval) (predict (fit #:rounds 6 #:params linear) deval))
    (check-equal? (booster-best-iteration continued) 5)
    (check-equal? (predict continued deval #:iteration-range 'best) (predict continued deval))
    (define worsening
      (fit #:rounds 3 #:from half #:params linear #:early-stopping-rounds 2 #:maximize? #t))
    (check-equal? (booster-best-iteration worsening) 3)
    (check-exn #rx"a gblinear model has only its last round, 5; without #:iteration-range"
               (lambda () (predict worsening deval #:iteration-range 'best)))))
