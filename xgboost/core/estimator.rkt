#lang racket/base

(require (only-in ffi/vector f32vector->list f32vector-ref)
         (only-in racket/dict in-dict)
         (only-in racket/list argmax make-list range)
         (only-in racket/match match match* match-define match-lambda)
         (only-in racket/set list->set set-member?)
         syntax/parse/define
         (only-in "../foreign.rkt" dmatrix-cols)
         (only-in "booster.rkt"
                  booster-best-iteration
                  booster-boosted-rounds
                  booster-feature-score
                  booster-num-feature
                  booster-objective
                  booster-outputs
                  gblinear?
                  predicts-in-place?)
         (only-in "categories.rkt" matrix-coding)
         (only-in "classes.rkt" label-cells labels->classes labels->codes)
         (only-in "dmatrix.rkt" dmatrix)
         (only-in "estimator-attribute.rkt"
                  booster-estimator
                  estimator
                  estimator-classes
                  estimator-kind
                  refuse-damaged
                  set-estimator!)
         (only-in "evaluation.rkt" evaluation-set-name)
         (only-in "features.rkt" check-width matrix-names model-names)
         (only-in "hyperparameters.rkt"
                  classifier-parameters
                  ranking-objective?
                  regressor-parameters)
         (only-in "input.rkt"
                  counted
                  data-names
                  feature-names
                  flat?
                  named-data?
                  refuse
                  row-values->f32vector
                  subject
                  used-columns)
         (only-in "parameter-table.rkt" define-with-parameters hyperparameters->params)
         (only-in "predict.rkt" inplace-predict predict)
         (only-in "train.rkt" evals-subject train))

(provide booster->xgb-classifier-result
         booster->xgb-regressor-result
         sent-params
         xgb-classifier-fit
         xgb-classifier-params ;; noqa
         xgb-classifier-predict
         xgb-classifier-predict-proba
         xgb-classifier-result-booster
         xgb-classifier-result-classes
         xgb-classifier-result-feature-importances
         xgb-classifier-result-n-features-in
         xgb-classifier-result?
         xgb-regressor-fit
         xgb-regressor-params ;; noqa
         xgb-regressor-predict
         xgb-regressor-result-booster
         xgb-regressor-result-feature-importances
         xgb-regressor-result-n-features-in
         xgb-regressor-result?)

;; missing: the marker that the model was fitted with, a flonum. To print one asks nothing of
;; the booster: that may configure it, which seeds the random numbers all boosters share.
(struct estimator-result (booster n-features-in missing))

(define (features-text result)
  (counted (estimator-result-n-features-in result) "feature" "features"))

(struct xgb-regressor-result estimator-result ()
  #:property prop:custom-write
  (lambda (result port _mode)
    (fprintf port "#<xgb-regressor-result: ~a>" (features-text result))))

(struct xgb-classifier-result estimator-result (classes)
  #:property prop:custom-write
  (lambda (result port _mode)
    (define classes (xgb-classifier-result-classes result))
    (fprintf port "#<xgb-classifier-result: ~a, ~a>"
             (features-text result)
             (counted (length classes) "class" "classes"))))

(define-syntax-parse-rule (define-accessors booster:id n-features-in:id importances:id)
  (begin
    (define booster estimator-result-booster)
    (define n-features-in estimator-result-n-features-in)
    (define (importances result)
      (feature-importances 'importances result))))

(define-accessors xgb-regressor-result-booster
  xgb-regressor-result-n-features-in
  xgb-regressor-result-feature-importances)

(define-accessors xgb-classifier-result-booster
  xgb-classifier-result-n-features-in
  xgb-classifier-result-feature-importances)

(define-with-parameters regressor-parameters (xgb-regressor-params) hyperparameters
  hyperparameters)
(define-with-parameters classifier-parameters (xgb-classifier-params) hyperparameters
  hyperparameters)

(define (->result who b own)
  (match-define (estimator kind missing classes) own)
  (define features (booster-num-feature b #:who who))
  (match kind
    ['regressor (xgb-regressor-result b features missing)]
    ['classifier (xgb-classifier-result b features missing classes)]))

(define (columns-by-name s names X)
  (define own (and names (named-data? X) (list->set (data-names X))))
  (cond
    [(not own) #f]
    [(findf (lambda (name) (not (set-member? own name))) names)
     => (lambda (absent)
          (refuse s "has no column that the model was trained with" "column" absent))]
    [else names]))

(define (sent-params params classes)
  (define objective
    (match classes
      [#f '()]
      [(list _ _) '((objective . "binary:logistic"))]
      [_ `((objective . "multi:softprob") (num_class . ,(length classes)))]))
  (append '((validate_parameters . #t)) params objective))

(define (fit X y
             #:who who
             #:kind kind
             #:params params
             #:rounds rounds
             #:ncol ncol
             #:columns columns
             #:missing missing
             #:categorical categorical
             #:unseen-category unseen-category
             #:sample-weight sample-weight
             #:eval-set eval-set
             #:sample-weight-eval-set eval-weights
             #:eval-metric eval-metric
             #:early-stopping-rounds early-stopping-rounds
             #:verbose-eval verbose-eval)
  (define classes
    (and (eq? kind 'classifier)
         (labels->classes (label-cells y X))))
  (define (read-target s target data)
    (if classes
        (labels->codes s (label-cells target data) classes)
        (row-values->f32vector s target data 'finite)))
  (define (read-weights s weights data)
    (and weights (row-values->f32vector s weights data 'nonnegative)))
  (define dtrain
    (dmatrix X
             #:ncol ncol
             #:columns (and (named-data? X)
                            (feature-names X columns (used-columns y sample-weight)))
             #:missing missing
             #:categorical categorical
             #:unseen-category unseen-category
             #:labels (read-target (subject who "y" '()) y X)
             #:weights (read-weights (subject who "#:sample-weight" '()) sample-weight X)
             #:subject (subject who "X" '())))
  (define (evaluation-set name data target weights)
    (define s (evals-subject who name))
    (define weights-subject (struct-copy subject s [what "#:sample-weight-eval-set"]))
    (define dm
      (dmatrix data
               #:ncol (and (flat? data) (dmatrix-cols dtrain))
               #:columns (columns-by-name s (matrix-names dtrain) data)
               #:missing missing
               #:unseen-category unseen-category
               #:features (matrix-coding dtrain)
               #:labels (read-target s target data)
               #:weights (read-weights weights-subject weights data)
               #:subject s))
    (check-width s (dmatrix-cols dtrain) (dmatrix-cols dm))
    dm)
  (define evals
    (for/list ([(data target) (in-dict eval-set)]
               [weights (in-list (or eval-weights (make-list (length eval-set) #f)))]
               [i (in-naturals)])
      (define name (evaluation-set-name i))
      (cons name (evaluation-set name data target weights))))
  (define b
    (train dtrain
           #:params (sent-params params classes)
           #:rounds rounds
           #:evals evals
           #:eval-metric eval-metric
           #:early-stopping-rounds early-stopping-rounds
           #:verbose-eval verbose-eval
           #:who who))
  (define own (estimator kind (real->double-flonum missing) classes))
  (set-estimator! b own)
  (->result who b own))

(define-syntax-parse-rule (define-fit name:id kind:id parameters:id) ;; noqa
  (define-with-parameters parameters
    (name X y ;; noqa
          #:ncol [ncol #f]
          #:columns [columns #f]
          #:missing [missing +nan.0]
          #:categorical [categorical #f]
          #:unseen-category [unseen-category 'error]
          #:sample-weight [sample-weight #f]
          #:eval-set [eval-set '()]
          #:sample-weight-eval-set [eval-weights #f]
          #:eval-metric [eval-metric #f]
          #:early-stopping-rounds [early-stopping-rounds #f]
          #:verbose-eval [verbose-eval #t])
    hyperparameters
    (fit X
         y
         #:who 'name
         #:kind 'kind
         #:params (hyperparameters->params parameters hyperparameters)
         #:rounds (hash-ref hyperparameters 'n-estimators)
         #:ncol ncol
         #:columns columns
         #:missing missing
         #:categorical categorical
         #:unseen-category unseen-category
         #:sample-weight sample-weight
         #:eval-set eval-set
         #:sample-weight-eval-set eval-weights
         #:eval-metric eval-metric
         #:early-stopping-rounds early-stopping-rounds
         #:verbose-eval verbose-eval)))

(define-fit xgb-regressor-fit regressor regressor-parameters)
(define-fit xgb-classifier-fit classifier classifier-parameters)

;; Up to the best round, as Python. A gblinear model has only its last round, and attributes
;; copied from another model may say a round that this one does not have.
(define (rounds-to-use who b)
  (define best (booster-best-iteration b #:who who))
  (if (and best
           (< best (booster-boosted-rounds b #:who who))
           (not (gblinear? b #:who who)))
      (cons 0 (add1 best))
      '(0 . 0)))

(define (predict-with result X unseen-category #:who who)
  (match-define (estimator-result b features missing) result)
  (define predict-rows (if (predicts-in-place? b #:who who) inplace-predict predict))
  (predict-rows b X
                #:ncol (and (flat? X) features)
                #:columns (columns-by-name (subject who "X" '()) (model-names b) X)
                #:missing missing
                #:unseen-category unseen-category
                #:iteration-range (rounds-to-use who b)
                #:who who))

(define (predict-probabilities result X unseen-category #:who who)
  (map (match-lambda
         [(? list? probabilities) probabilities]
         [probability (list (- 1.0 probability) probability)])
       (predict-with result X unseen-category #:who who)))

(define (xgb-regressor-predict result X #:unseen-category [unseen-category 'error])
  (predict-with result X unseen-category #:who 'xgb-regressor-predict))

(define (xgb-classifier-predict-proba result X #:unseen-category [unseen-category 'error])
  (predict-probabilities result X unseen-category #:who 'xgb-classifier-predict-proba))

(define (xgb-classifier-predict result X #:unseen-category [unseen-category 'error])
  (define classes (xgb-classifier-result-classes result))
  (for/list ([row (in-list
                   (predict-probabilities result X unseen-category #:who 'xgb-classifier-predict))])
    (match-define (cons class _) (argmax cdr (map cons classes row)))
    class))

;; As Python's `feature_importances_`: a share of the total for each feature, or for a
;; gblinear model of several classes a list of them. The scores leave out features without
;; one, and are asked for by place, as a feature may have any name.
(define (feature-importances who result)
  (match-define (estimator-result b features _) result)
  (define names
    (for/list ([i (in-range features)])
      (format "f~a" i)))
  (match-define (hash* ['features scored] ['shape shape] ['scores scores])
    (booster-feature-score b
                           #:importance-type (if (gblinear? b #:who who) "weight" "gain")
                           #:feature-names names
                           #:who who))
  (define outputs
    (match shape
      [(list _ outputs) outputs]
      [_ #f]))
  (define total (apply + (f32vector->list scores)))
  (define (share i)
    (if (zero? total) 0.0 (/ (f32vector-ref scores i) total)))
  (define shares
    (for/hash ([name (in-list scored)] [i (in-naturals)])
      (values name
              (if outputs
                  (map share (range (* i outputs) (* (add1 i) outputs)))
                  (share i)))))
  (for/list ([name (in-list names)])
    (hash-ref shares name 0.0)))

(define (saved-estimator who kind b)
  (define own (booster-estimator who b))
  (when (and own (not (eq? (estimator-kind own) kind)))
    (raise-arguments-error who (format "the model is not a ~a" kind) "kind" (estimator-kind own)))
  own)

(define (booster->xgb-regressor-result b)
  (define who 'booster->xgb-regressor-result)
  (define own (saved-estimator who 'regressor b))
  (define objective (booster-objective b #:who who))
  (when (ranking-objective? objective)
    (raise-arguments-error who "the model is not a regressor" "objective" objective))
  (->result who b (or own (estimator 'regressor +nan.0 #f))))

(define (class-count who b)
  (define objective (booster-objective b #:who who))
  (define outputs (booster-outputs b #:who who))
  (match* (objective outputs)
    [("binary:logistic" 1) 2]
    [("multi:softprob" (? (lambda (count) (> count 1)))) outputs]
    [((or "binary:logistic" "multi:softprob") _)
     (raise-arguments-error who
                            "the model does not choose one of several classes for each row"
                            "objective" objective
                            "outputs" outputs)]
    [(_ _)
     (raise-arguments-error who
                            "the model's objective does not give the probability of each class"
                            "objective" objective)]))

(define (booster->xgb-classifier-result b)
  (define who 'booster->xgb-classifier-result)
  (define own (saved-estimator who 'classifier b))
  (define count (class-count who b))
  (unless (or (not own) (= (length (estimator-classes own)) count))
    (refuse-damaged who b))
  (->result who b (or own (estimator 'classifier +nan.0 (range count)))))
