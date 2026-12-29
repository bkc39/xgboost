#lang racket/base

;; Which data goes with which model: numbers, codes and categories, in prediction, in
;; training, in evaluation sets and in training that goes on from a model.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-missing dataset-table)
           ffi/vector
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/list make-list range take)
           rackunit
           "../main.rkt"
           "categorical-table.rkt"
           "fixtures.rkt")

  ;; Each of these is the same feature. The code of category n of `integers` is 2 - n.
  (define codes '(0 1 2 1 0 2 2 0 1 0 1 2))
  (define numbers (map exact->inexact codes))
  (define text (map (lambda (code) (list-ref '("blue" "green" "red") code)) codes))
  (define integers (map (lambda (code) (- 2 code)) codes))
  (define by-code '(("color" 2 1 0)))

  (define (table-of cells)
    (dataset-table '("color" "size") (list cells sizes)))
  (define rows (map list codes sizes))

  (define matrices
    (list (cons 'numbers (dmatrix (table-of numbers) #:labels toy-labels))
          (cons 'codes (dmatrix (table-of codes) #:labels toy-labels #:feature-types '("c" "float")))
          (cons 'text (dmatrix (table-of text) #:labels toy-labels #:categorical #t))
          (cons 'integers (dmatrix (table-of integers) #:labels toy-labels #:categorical by-code))))
  (define models
    (for/list ([(kind dm) (in-dict matrices)])
      (cons kind (fit dm))))

  (define (expected-of model [cells codes])
    (predict model (map list cells sizes) #:validate-features? #f))

  ;; Checks each line '(given outcome ...), with an outcome for each of `models`.
  (define (check-each lines check)
    (for* ([line (in-list lines)]
           [(entry outcome) (in-parallel models (cdr line))])
      (with-check-info (['given (car line)] ['model (car entry)])
        (check (cdr entry) (car line) outcome))))

  (test-case "the columns of a table are read as the model's features"
    (define booleans (map (lambda (code) (= code 1)) codes))
    (define columns (hash 'text text 'string text 'categorical text 'enum text
                          'integer integers 'number numbers 'boolean booleans))
    (define as-numbers
      (hash 'integer integers
            'number codes
            'boolean (map (lambda (cell) (if cell 1 0)) booleans)))
    (check-each
     '((text error error recoded error)
       (string error error recoded error)
       (categorical error error recoded error)
       (enum error error recoded error)
       (integer read read error recoded)
       (number read read error error)
       (boolean read error error error))
     (lambda (model given outcome)
       (define cells (hash-ref columns given))
       (define X
         (if (memq given '(text integer number))
             (table-of cells)
             (columns->dataframe `(("color" ,@cells) ("size" ,@sizes)) given)))
       (for* ([predict (in-list (list predict inplace-predict))] [validate? (in-list '(#t #f))])
         (define (run) (predict model X #:validate-features? validate?))
         (case outcome
           [(error) (check-exn #rx"predict: X has a column .*column: \"color\"" run)]
           [(read) (check-equal? (run) (expected-of model (hash-ref as-numbers given)))]
           [else (check-equal? (run) (expected-of model))])))))

  (test-case "data without columns is codes, which a model with categories refuses, unless asked"
    (define flat (list->f32vector (map exact->inexact (apply append rows))))
    (define columns (list (list->f32vector numbers) (list->f32vector sizes)))
    (define indptr (list->u64vector (range 0 25 2)))
    (define indices
      (list->u32vector (for*/list ([_ (in-range 12)] [j (in-range 2)]) j)))
    (define calls
      (hash "rows"
            (lambda (model v?) (predict model rows #:validate-features? v?))
            "rows in place"
            (lambda (model v?) (inplace-predict model rows #:validate-features? v?))
            "flat"
            (lambda (model v?) (predict model flat #:ncol 2 #:validate-features? v?))
            "flat in place"
            (lambda (model v?) (inplace-predict model flat #:ncol 2 #:validate-features? v?))
            "CSR"
            (lambda (model v?)
              (inplace-predict-csr model indptr indices flat 2 #:validate-features? v?))
            "columns"
            (lambda (model v?) (inplace-predict-columns model columns #:validate-features? v?))))
    (for* ([(form call) (in-hash calls)] [(kind model) (in-dict models)])
      (with-check-info (['form form] ['model kind])
        (check-equal? (call model #f) (expected-of model))
        (if (memq kind '(numbers codes))
            (check-equal? (call model #t) (expected-of model))
            (check-exn #rx"has no categories, but the model has;.*feature: \"color\""
                       (lambda () (call model #t)))))))

  (define mismatch
    (string-append "a categorical feature where the model has numbers"
                   "|the model's categories; make it with #:categorical .booster-categories model."
                   "|categories where the model was trained on codes"
                   "|numbers where the model has codes; give it the type \"c\""))

  ;; Numbers will do for codes, except in training.
  (test-case "a DMatrix must have the model's categories, unless prediction is asked not to check"
    (check-each
     '((numbers same untrained error error)
       (codes error same error error)
       (text error error same error)
       (integers error error error same))
     (lambda (model given outcome)
       (define dm (dict-ref matrices given))
       (define (refused who thunk)
         (check-exn (pregexp (format "^~a: .*(~a).*feature: \"color\"" who mismatch)) thunk))
       (define grown (bytes->booster (booster->bytes model)))
       (define zeros (make-f32vector 12 1.0))
       (define evals (list (cons "set" dm)))
       (check-equal? (predict model dm #:validate-features? #f) (expected-of model))
       (cond
         [(eq? outcome 'error)
          (refused 'predict (lambda () (predict model dm)))
          (refused 'booster-eval-one-iter (lambda () (booster-eval-one-iter model 0 evals)))]
         [else
          (check-equal? (predict model dm) (expected-of model))
          (booster-eval-one-iter model 0 evals)])
       (cond
         [(eq? outcome 'same)
          (booster-update-one-iter! grown 3 dm)
          (booster-train-one-iter! grown 4 dm zeros zeros)
          (check-equal? (booster-boosted-rounds grown) 5)
          (check-equal? (booster-categories grown) (booster-categories model))]
         [else
          (refused 'booster-update-one-iter! (lambda () (booster-update-one-iter! grown 3 dm)))
          (refused 'booster-train-one-iter!
                   (lambda () (booster-train-one-iter! grown 3 dm zeros zeros)))
          (refused 'train (lambda () (fit dm #:from model)))
          (check-equal? (booster-boosted-rounds grown) 3)]))))

  (test-case "a DMatrix without the last features need not have their categories"
    (define columns `(("size" ,@sizes) ("color" ,@text)))
    (define model (fit (columns->table columns) #:categorical #t))
    (define narrow (dmatrix (map list sizes) #:feature-names '("size")))
    (booster-set-feature-names! model '())
    (check-equal? (predict model narrow)
                  (predict model (map (lambda (size) (list size +nan.0)) sizes)
                           #:validate-features? #f)))

  (test-case "the DMatrix of an evaluation set must have the categories of the training data"
    (for* ([(kind dtrain) (in-dict matrices)] [(given dm) (in-dict matrices)])
      (define (run) (fit dtrain #:evals (list (cons "set" dm))))
      (with-check-info (['training kind] ['given given])
        (if (or (eq? kind given) (and (eq? kind 'codes) (eq? given 'numbers)))
            (check-equal? (booster->model-bytes (run))
                          (booster->model-bytes (dict-ref models kind)))
            (check-exn (pregexp (format "^train: #:evals .*(~a).*evaluation set: \"set\"" mismatch))
                       run)))))

  (define (table-with-labels chosen [cells text])
    (columns->table
     (select-rows `(("color" ,@cells) ("size" ,@sizes) ("y" ,@toy-labels)) chosen)))
  (define all-rows (range 12))
  (define few-rows '(1 2 8))

  (define (train-table X
                       #:categorical [categorical #t]
                       #:unseen-category [unseen-category 'error]
                       #:evals [evals '()]
                       #:from [from #f]
                       #:rounds [rounds 3])
    (train X
           #:labels "y"
           #:categorical categorical
           #:unseen-category unseen-category
           #:evals (for/list ([X (in-list evals)] [i (in-naturals)]) (cons (format "set ~a" i) X))
           #:from from
           #:rounds rounds
           #:verbosity 0
           #:verbose-eval #f))

  (test-case "a table of #:evals is read by the categories of the training data"
    (define X (table-with-labels all-rows))
    (define few (table-with-labels few-rows))
    (for ([categorical (in-list '(#t ("color") (("color" "red" "blue" "green"))))])
      (define dm (dmatrix X #:labels "y" #:categorical categorical))
      (define few-dm (dmatrix-slice dm few-rows))
      (define model (train-table X #:categorical categorical #:evals (list few X)))
      (check-equal? (booster-eval-history model)
                    (booster-eval-history
                     (train-table X #:categorical categorical #:evals (list few-dm dm)))))
    (define strange (table-with-labels few-rows (map (lambda (cell) (string-append cell "?")) text)))
    (check-exn #rx"^train: #:evals .*values: '\\(\"green\\?\" \"red\\?\"\\).*evaluation set: \"set 0\""
               (lambda () (train-table X #:evals (list strange))))
    (define missing (dmatrix-slice (dmatrix (table-with-labels all-rows (make-list 12 dataset-missing))
                                            #:labels "y"
                                            #:categorical '(("color" "blue" "green" "red")))
                                   few-rows))
    (check-equal? (booster-eval-history
                   (train-table X #:unseen-category 'missing #:evals (list strange)))
                  (booster-eval-history (train-table X #:evals (list missing)))))

  (test-case "a table to go on with is read by the categories of the model"
    (define first-half (table-with-labels '(0 2 5 6 11)))
    (define second-half (table-with-labels few-rows))
    (define model
      (train-table first-half #:categorical '(("color" "red" "green" "blue" "white"))))
    (define coded (dmatrix second-half #:labels "y" #:categorical (booster-categories model)))
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "model.ubj"))
       (save-model model file)
       (for* ([from (in-list (list model file (booster->model-bytes model)))]
              [categorical (in-list (list #f #t '("color") (booster-categories model)))])
         (define grown (train-table second-half #:categorical categorical #:from from))
         (check-equal? (booster-boosted-rounds grown) 6)
         (check-equal? (booster-categories grown) (booster-categories model))
         (check-equal? (predict grown coded)
                       (predict (train coded #:from from #:rounds 3 #:verbosity 0) coded)))
       (for ([from (in-list (list model file))])
         (check-exn #rx"^train: X does not have the model's categories;.*feature: \"color\""
                    (lambda ()
                      (train-table second-half
                                   #:categorical '(("color" "green" "red" "blue" "white"))
                                   #:from from)))
         (define strange (table-with-labels few-rows (make-list 12 "mauve")))
         (check-exn #rx"^train: X has .*#:unseen-category 'missing.*values: '\\(\"mauve\"\\)"
                    (lambda () (train-table strange #:from from)))
         (check-equal? (booster-boosted-rounds
                        (train-table strange #:from from #:unseen-category 'missing))
                       6)))))

  (test-case "training that goes on from codes, or from numbers, checks its data too"
    (define (go-on kind X #:categorical [categorical #f])
      (fit X #:from (dict-ref models kind) #:categorical categorical))
    (check-equal? (booster-boosted-rounds (go-on 'codes (table-of codes))) 6)
    (define unnamed (fit (dmatrix rows #:labels toy-labels #:feature-types '("c" "q"))))
    (check-equal? (booster-boosted-rounds (fit rows #:from unnamed)) 6)
    (check-exn #rx"^train: X has a code .*feature: 0.*row: 1.*code: -1.0"
               (lambda () (fit '((0 1.0) (-1 1.0)) #:labels '(1 2) #:from unnamed)))
    (check-exn #rx"^train: X has a code .*feature: \"color\".*row: 11.*code: 1.5"
               (lambda () (go-on 'codes (table-of (append (take numbers 11) '(1.5))))))
    (check-exn #rx"^train: X has a column that is not of codes.*column: \"color\""
               (lambda () (go-on 'codes (table-of text))))
    (check-exn #rx"^train: X has categories where the model was trained on codes.*feature: \"color\""
               (lambda () (go-on 'codes (table-of text) #:categorical #t)))
    (check-exn #rx"^train: X has a column that is not numeric.*column: \"color\""
               (lambda () (go-on 'numbers (table-of text))))
    (check-exn #rx"^train: X has a categorical feature where the model has numbers"
               (lambda () (go-on 'numbers (table-of text) #:categorical #t)))
    (define nameless (dmatrix (table-of text) #:labels toy-labels #:categorical #t))
    (dmatrix-set-feature-names! nameless '())
    (check-exn #rx"^train: X does not have the model's categories.*feature: 0"
               (lambda () (fit rows #:from (fit nameless)))))

  (test-case "a model without rounds takes the categories, one with rounds of numbers does not"
    (define dm (dict-ref matrices 'text))
    (define untrained (fit dm #:rounds 0))
    (check-equal? (booster-categories untrained) '(("color" "blue" "green" "red")))
    (check-equal? (booster-feature-types untrained) '("c" "float"))
    (define typeless (fit (dmatrix rows #:labels toy-labels)))
    (check-equal? (booster-feature-types typeless) '())
    (check-exn #rx"^booster-update-one-iter!: .*a categorical feature where the model has numbers"
               (lambda () (booster-update-one-iter! typeless 3 dm)))
    (check-equal? (booster-categories typeless) '()))

  (test-case "rows to go on with are codes where the model has them"
    (define dm (dmatrix rows #:labels toy-labels #:feature-types '("c" "float")))
    (define model (fit dm))
    (define continued (fit rows #:from model))
    (check-equal? (booster->model-bytes continued) (booster->model-bytes (fit dm #:from model)))
    (check-equal? (length (booster-dump continued)) 6))

  (test-case "an evaluation set does not give a model its types"
    (define (unnamed [types #f])
      (dmatrix rows #:labels toy-labels #:feature-types types))
    (define numeric (fit rows))
    (check-equal? (booster->model-bytes
                   (fit rows #:evals (list (cons "set" (unnamed '("int" "q"))))))
                  (booster->model-bytes numeric))
    (define codes-set (list (cons "set" (unnamed '("c" "float")))))
    (define refusal
      "#:evals has a categorical feature where the model has numbers.*evaluation set: \"set\"")
    (for ([rounds (in-list '(0 3))])
      (check-exn (regexp (string-append "^train: " refusal))
                 (lambda () (fit rows #:evals codes-set #:rounds rounds))))
    (define step (fit (unnamed) #:rounds 0))
    (for ([evals (in-list (list codes-set (list (cons "set" (dict-ref matrices 'text)))))])
      (check-exn #rx"Model is not yet initialized" (lambda () (booster-eval-one-iter step 0 evals)))
      (check-equal? (booster-feature-types step) '())
      (check-equal? (booster-categories step) '()))
    (booster-set-feature-names! step '())
    (booster-update-one-iter! step 0 (unnamed))
    (check-exn #rx"^booster-eval-one-iter: evals has a categorical feature .*set: \"set\""
               (lambda () (booster-eval-one-iter step 0 codes-set))))

  (test-case "the model that early stopping gives has the categories"
    (define X (table-with-labels all-rows))
    (define stopped
      (train X #:labels "y" #:categorical #t #:evals (list (cons "set" X)) #:maximize? #t
             #:early-stopping-rounds 1 #:rounds 6 #:verbosity 0 #:verbose-eval #f))
    (check-true (< (booster-boosted-rounds stopped) 6))
    (check-equal? (booster-categories stopped) '(("color" "blue" "green" "red")))))
