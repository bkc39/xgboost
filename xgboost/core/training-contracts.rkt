#lang racket/base

;; The contracts of what a training is given besides its data.

(require (only-in ffi/vector f32vector?)
         (only-in racket/contract/base
                  ->
                  ->i
                  cons/c
                  flat-named-contract
                  if/c
                  listof
                  non-empty-listof
                  or/c
                  rename-contract)
         (only-in racket/format ~a ~e ~s)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match-lambda)
         (only-in racket/math infinite? nan?)
         (only-in "../foreign.rkt" booster? dmatrix?)
         (only-in "booster.rkt" param-key->string param-value->string params->pairs)
         (only-in "input-contracts.rkt"
                  agrees
                  data-source
                  explained
                  given
                  input-agrees
                  labels-per-row)
         (only-in "input.rkt"
                  column-name->string
                  counted
                  data-names
                  named-data?
                  named-label-columns
                  numbers?
                  used-columns))

(provide checkpoint-name/c
         eta/c
         eval-history/c
         eval-metric/c
         evals/c
         hook/c
         metric-fn/c
         needs-evals
         param-value/c
         params-problem
         params/c
         rates/c
         trained/c
         training-input-agrees)

(define (training-input-agrees X ncol columns labels weights objective-fn)
  (if (or (dmatrix? X) (given labels) (given objective-fn))
      (input-agrees (data-source X ncol columns)
                    #:named `(("#:labels" . ,labels) ("#:weights" . ,weights)))
      "#:labels is missing: raw data needs it, or an #:objective-fn"))

(define (evals/c X labels weights columns)
  (define used (used-columns #:labels labels weights))
  (define width (labels-per-row X (given labels)))
  (define (named-set-problem set)
    (cond
      [(not (named-data? X)) "can be a table or a DataFrame only when X is one; make it a DMatrix"]
      [(null? (named-label-columns labels))
       "needs #:labels to name a column; or make it a DMatrix, with its labels"]
      [(numbers? (given weights))
       "needs #:weights to name a column; or make it a DMatrix, with its weights"]
      [else
       (define names (data-names set))
       (for/first ([column (in-list (append used (or (given columns) '())))]
                   #:unless (member (column-name->string column) names))
         (~a "has no column named " (~s column)))]))
  (define (width-problem own)
    (and own
         width
         (not (= own width))
         (~a "has " (counted own "label" "labels") " for each row, the training data " width)))
  (define (set-problem name set)
    (define problem
      (cond
        [(dmatrix? set) (width-problem (labels-per-row set #f))]
        [(named-data? set) (named-set-problem set)]
        [else "has nowhere to carry labels; make it a DMatrix"]))
    (and problem (~a "evaluation set " (~s name) " " problem)))
  (define (names-problem names)
    (cond
      [(findf (lambda (name) (regexp-match? #rx"[\t\n\0]" name)) names)
       => (lambda (name) (~a "name " (~s name) " has a tab, a newline or a NUL"))]
      [(check-duplicates names) => (lambda (name) (~a "name " (~s name) " is there twice"))]
      [else #f]))
  (explained 'evals/c
             (match-lambda
               [(list (cons (? string? names) sets) ...) ;; noqa
                (or (names-problem names) (ormap set-problem names sets))]
               [_ "expected a list of pairs of a name and an evaluation set"])))

(define (needs-evals keyword v evals [needed "an evaluation set in #:evals"])
  (agrees (and (given v)
               (null? (or (given evals) '()))
               (~a keyword " needs " needed))))

(define metric-name/c (or/c string? symbol?))
(define eval-metric/c (or/c #f metric-name/c (non-empty-listof metric-name/c)))
(define metric-score/c (cons/c string? real?))
(define metric-fn/c
  (-> f32vector? dmatrix? (or/c metric-score/c (non-empty-listof metric-score/c))))

;; In `cv` a hook gets the folds' boosters, and a score is a mean and a deviation.
(define trained/c (or/c booster? (non-empty-listof booster?)))
(define score/c (or/c flonum? (cons/c flonum? flonum?)))
(define round-scores/c (listof (cons/c string? (listof (cons/c string? score/c)))))

(define hook/c
  (-> trained/c exact-nonnegative-integer? round-scores/c (or/c boolean? void?)))

(define checkpoint-name/c
  (explained 'checkpoint-name/c
             (match-lambda
               [(? string? name)
                #:when (not (regexp-match? #rx"\0" name))
                (define-values (base _file _directory?) (split-path (string-append name "_0.ubj")))
                (and (path? base)
                     "the name of a checkpoint is not a path; it goes into the directory")]
               [_ "expected a string without a NUL"])))

;; XGBoost keeps a learning rate as a float32, whose largest is this.
(define largest-rate 3.4028234663852886e38)

(define (rate-problem rate round)
  (and (not (and (real? rate) (<= 0 rate largest-rate)))
       (~a "the rate of round " round ", " (~s rate) ", is not a finite number >= 0")))

(define (rate/c round)
  (explained 'rate/c (lambda (rate) (rate-problem rate round))))

(define (rates-problem rates)
  (if (list? rates)
      (for/or ([rate (in-list rates)]
               [round (in-naturals)])
        (rate-problem rate round))
      "expected a procedure or a list of rates"))

(define rates/c
  (rename-contract (if/c procedure?
                         (->i ([round exact-nonnegative-integer?]) [rate (round) (rate/c round)])
                         (explained 'rates/c rates-problem))
                   'rates/c))

(define eval-history/c
  (flat-named-contract 'eval-history/c
                       (listof (cons/c string? (listof (cons/c string? (listof flonum?)))))))

;; A list of one is the slip (list key value) for (cons key value).
(define param-value?
  (or/c string? symbol? keyword? boolean? real? (cons/c real? (non-empty-listof real?))))

;; They limit or shrink a tree, so with infinity it has no splits, or its leaves are 0.
;; XGBoost takes it for others too, as eta, and then predicts NaN.
(define unlimited
  '("gamma" "min_split_loss" "lambda" "reg_lambda" "alpha" "reg_alpha" "min_child_weight"))

(define (too-large? v)
  (and (rational? v) (infinite? (real->double-flonum v))))

(define no-float "the number has no finite float")

(define (number-problem key v)
  (cond
    [(nan? v) "a parameter cannot be NaN"]
    [(too-large? v) no-float]
    [(rational? v) #f]
    [(and (positive? v) (member key unlimited)) #f]
    [else "this parameter cannot be infinite"]))

;; How XGBoost reads a number in a text; so "nan" in a text of other words is not one.
(define number-word
  (pregexp (string-append "^[+-]?(?i:nan(\\(\\w*\\))?|inf(inity)?|(\\d+[.]?\\d*|[.]\\d+)"
                          "(e[+-]?\\d+)?)$")))

(define (word-problem key word)
  (match word
    [(pregexp #px"(?i:nan)") (number-problem key +nan.0)]
    [(pregexp #px"^-(?i:inf)") (number-problem key -inf.0)]
    [(pregexp #px"(?i:inf)") (number-problem key +inf.0)]
    [_ (and (infinite? (string->number word 10 'number-or-false 'decimal-as-inexact)) no-float)]))

(define (text-problem key text)
  (define words (regexp-match* #px"(?i:nan)\\(\\w*\\)|[^][(),\\s]+" text))
  (and (andmap (lambda (word) (regexp-match? number-word word)) words)
       (for/or ([word (in-list words)]) (word-problem key word))))

(define (value-problem key value)
  (match value
    [(? real?) (number-problem key value)]
    [(? pair? (? param-value?))
     (if (ormap too-large? value)
         "a number has no finite float"
         (for/or ([n (in-list value)]) (number-problem key n)))]
    [(? param-value?) (text-problem key (param-value->string value))]
    [(list (? param-value? only)) (~a (~s value) " is a list; write " (~s only))]
    [_ "expected a string, symbol, keyword, number, boolean or list of two or more numbers"]))

(define (param-value/c key)
  (explained 'param-value/c (lambda (value) (value-problem (param-key->string key) value))))

(define eta/c
  (explained '(or/c #f param-value/c) (lambda (value) (and value (value-problem "eta" value)))))

(define (param-problem entry)
  (match entry
    [(cons (? (or/c string? symbol? keyword?) key) (? param-value? value))
     (define problem (value-problem (param-key->string key) value))
     (and problem (~a (~e entry) ": " problem))]
    [(list key value) (~a (~s entry) " is a list; write " (~s (cons key value)))]
    [_ (~a (~s entry) " is not a name paired with a string, symbol, number, boolean or list of "
           "two or more numbers")]))

(define (params-problem params)
  (if (or (not params) (hash? params) (list? params))
      (ormap param-problem (params->pairs params))
      "expected a hash or an association list"))

;; A hash with both of the first keys is one of `xgb-regressor-params` and the like, for which
;; the number of trees of a forest, or of rounds, would be lost. XGBoost refuses #f for each of
;; the others, whatever the booster.
(define (fit-params-problem params)
  (and (hash? params)
       (hash-has-key? params 'n-estimators)
       (or (hash-has-key? params 'n-jobs)
           (ormap (lambda (key) (not (hash-ref params key #t)))
                  '(device learning-rate multi-strategy reg-alpha reg-lambda)))
       "this is for a fit, as xgb-regressor-fit; leave out n-estimators and each #f"))

(define params/c
  (explained 'params/c (lambda (params) (or (fit-params-problem params) (params-problem params)))))
