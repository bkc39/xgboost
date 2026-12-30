#lang racket/base

(require (for-syntax racket/base)
         (only-in ffi/vector f32vector->list f32vector-ref)
         (only-in racket/dict in-dict)
         (only-in racket/list argmax make-list range)
         (only-in racket/match match match* match-define match-lambda)
         (only-in racket/set list->set set-member?)
         syntax/parse/define
         (only-in "../foreign.rkt" dmatrix-cols)
         (only-in "../foreign/structs.rkt" quantile-dmatrix?)
         (only-in "booster.rkt"
                  booster-best-iteration
                  booster-feature-score
                  booster-num-feature
                  booster-objective
                  booster-outputs
                  gblinear?
                  predicts-in-place?)
         (only-in "classes.rkt"
                  evaluation-text?
                  label-cells
                  label-places
                  labels->classes
                  labels->codes)
         (only-in "estimator-attribute.rkt"
                  booster-estimator
                  estimator
                  estimator-classes
                  estimator-kind
                  refuse-damaged
                  set-estimator!)
         (only-in "evaluation.rkt" evaluation-set-name)
         (only-in "features.rkt" matrix-names model-names)
         (only-in "fit-matrix.rkt" fit-matrix)
         (only-in "hyperparameters.rkt"
                  classifier-parameters
                  forest-classifier-parameters
                  forest-regressor-parameters
                  ranking-objective?
                  regressor-parameters)
         (only-in "input.rkt"
                  counted
                  data-names
                  feature-names
                  flat?
                  named-data?
                  refuse
                  subject
                  used-columns)
         (only-in "parameter-table.rkt"
                  define-params
                  define-with-parameters
                  hyperparameters->params)
         (only-in "predict.rkt" inplace-predict predict)
         (only-in "row-values.rkt"
                  label-columns
                  labels->f32vector
                  row-values->f32vector
                  row-values->u32vector)
         (only-in "train.rkt" evals-subject train))

(provide (rename-out [estimator-result-booster xgb-classifier-result-booster]
                     [estimator-result-booster xgb-regressor-result-booster]
                     [estimator-result-feature-importances xgb-classifier-result-feature-importances]
                     [estimator-result-feature-importances xgb-regressor-result-feature-importances]
                     [estimator-result-n-features-in xgb-classifier-result-n-features-in]
                     [estimator-result-n-features-in xgb-regressor-result-n-features-in])
         ->result
         booster->xgb-classifier-result
         booster->xgb-regressor-result
         define-fit
         estimator-result-feature-importances
         (struct-out estimator-result)
         features-text
         predict-with
         saved-estimator
         sent-params
         xgb-classifier-fit
         xgb-classifier-params ;; noqa
         xgb-classifier-predict
         xgb-classifier-predict-proba
         xgb-classifier-result-classes
         xgb-classifier-result?
         xgb-regressor-fit
         xgb-regressor-params ;; noqa
         xgb-regressor-predict
         xgb-regressor-result?
         xgb-rf-classifier-fit
         xgb-rf-classifier-params ;; noqa
         xgb-rf-regressor-fit
         xgb-rf-regressor-params) ;; noqa

;; own: the `estimator` of the model. To print one asks nothing of the booster: that may
;; configure it, which seeds the random numbers all boosters share.
(struct estimator-result (booster n-features-in own))

(define (features-text result)
  (counted (estimator-result-n-features-in result) "feature" "features"))

(struct xgb-regressor-result estimator-result ()
  #:property prop:custom-write
  (lambda (result port _mode)
    (fprintf port "#<xgb-regressor-result: ~a>" (features-text result))))

(struct xgb-classifier-result estimator-result ()
  #:property prop:custom-write
  (lambda (result port _mode)
    (define classes (xgb-classifier-result-classes result))
    (fprintf port "#<xgb-classifier-result: ~a, ~a>"
             (features-text result)
             (counted (length classes) "class" "classes"))))

(define (xgb-classifier-result-classes result)
  (estimator-classes (estimator-result-own result)))

(define-params xgb-regressor-params regressor-parameters)
(define-params xgb-classifier-params classifier-parameters)
(define-params xgb-rf-regressor-params forest-regressor-parameters)
(define-params xgb-rf-classifier-params forest-classifier-parameters)

(define (->result make-result who b own)
  (make-result b (booster-num-feature b #:who who) own))

;; names: those of the model's features, or #f; used: the columns of X that are no features.
(define (columns-by-name s names X [used '()])
  (define own (and (named-data? X) (list->set (data-names X))))
  (cond
    [(not own) #f]
    [(not names) (and (pair? used) (feature-names X #f used))]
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
             #:result make-result
             #:params params
             #:rounds rounds
             #:ncol ncol
             #:columns columns
             #:missing missing
             #:categorical categorical
             #:unseen-category unseen-category
             #:sample-weight sample-weight
             #:group [group #f]
             #:qid [qid #f]
             #:eval-set eval-set
             #:sample-weight-eval-set eval-weights
             #:eval-group [eval-groups #f]
             #:eval-qid [eval-qids #f]
             #:eval-metric eval-metric
             #:early-stopping-rounds early-stopping-rounds
             #:verbose-eval verbose-eval)
  (define classifier? (eq? kind 'classifier))
  (define classes
    (and classifier?
         (labels->classes (label-cells y X))))
  (define (read-target s target data #:text? text?)
    (if classes
        (labels->codes s
                       (label-cells target data #:text? text?)
                       classes
                       #:places (label-places target data #:text? text?))
        (labels->f32vector s target data)))
  (define (read-weights s weights data)
    (and weights (row-values->f32vector s weights data 'nonnegative)))
  (define sent (sent-params params classes))
  (define dtrain
    (fit-matrix X
                #:params sent
                #:ncol ncol
                #:columns
                (and (named-data? X)
                     (feature-names X
                                    columns
                                    (used-columns #:labels (label-columns y X #:text? classifier?)
                                                  sample-weight
                                                  qid)))
                #:missing missing
                #:categorical categorical
                #:unseen-category unseen-category
                #:labels (read-target (subject who "y" '()) y X #:text? #t)
                #:group group
                #:qid qid
                #:weights (read-weights (subject who "#:sample-weight" '()) sample-weight X)
                #:subject (subject who "X" '())))
  (define (evaluation-set name data target #:weights weights #:group sizes #:qid ids)
    (define s (evals-subject who name))
    (define (argument keyword)
      (struct-copy subject s [what keyword]))
    (fit-matrix data
                #:params sent
                #:ref dtrain
                #:ncol (and (flat? data) (dmatrix-cols dtrain))
                #:columns (columns-by-name s (matrix-names dtrain) data)
                #:missing missing
                #:unseen-category unseen-category
                #:labels (read-target s target data #:text? (evaluation-text? y X))
                #:group (and sizes (row-values->u32vector (argument "#:eval-group") sizes data))
                #:qid (and ids
                           (row-values->u32vector (argument "#:eval-qid") ids data
                                                  #:nondecreasing? #t))
                #:weights (read-weights (argument "#:sample-weight-eval-set") weights data)
                #:subject s))
  ;; XGBoost has put the values of a matrix of values into bins for the training, which may
  ;; score a row otherwise than its values do.
  (define (training-data? . arguments)
    (and (quantile-dmatrix? dtrain)
         (andmap eq? arguments (list X y sample-weight group qid))))
  (define (for-each-set per-set)
    (or per-set (make-list (length eval-set) #f)))
  (define evals
    (for/list ([(data target) (in-dict eval-set)]
               [weights (in-list (for-each-set eval-weights))]
               [sizes (in-list (for-each-set eval-groups))]
               [ids (in-list (for-each-set eval-qids))]
               [i (in-naturals)])
      (define name (evaluation-set-name i))
      (cons name
            (if (training-data? data target weights sizes ids)
                dtrain
                (evaluation-set name data target #:weights weights #:group sizes #:qid ids)))))
  (define b
    (train dtrain
           #:params sent
           #:rounds rounds
           #:evals evals
           #:eval-metric eval-metric
           #:early-stopping-rounds early-stopping-rounds
           #:verbose-eval verbose-eval
           #:own-bins? #t
           #:who who))
  (define own (estimator kind (real->double-flonum missing) classes))
  (set-estimator! b own)
  (->result make-result who b own))

(define-syntax-parse-rule (define-fit name:id parameters:id ;; noqa
                            #:kind kind:id
                            #:result make-result:id
                            (~optional (~seq #:rounds fixed-rounds:expr))
                            (~optional (~seq #:verbose-eval shown:expr) #:defaults ([shown #'#t]))
                            (~optional (~seq #:options ((~seq keyword:keyword [option:id absent:expr])
                                                        ...))))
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
          #:verbose-eval [verbose-eval shown]
          (~? (~@ (~@ keyword [option absent]) ...)))
    hyperparameters
    (fit X
         y
         #:who 'name
         #:kind 'kind
         #:result make-result
         #:params (hyperparameters->params parameters hyperparameters)
         #:rounds (~? fixed-rounds (hash-ref hyperparameters 'n-estimators))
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
         #:verbose-eval verbose-eval
         (~? (~@ (~@ keyword option) ...)))))

(define-fit xgb-regressor-fit regressor-parameters
  #:kind regressor
  #:result xgb-regressor-result)
(define-fit xgb-classifier-fit classifier-parameters
  #:kind classifier
  #:result xgb-classifier-result)
(define-fit xgb-rf-regressor-fit forest-regressor-parameters
  #:kind regressor
  #:result xgb-regressor-result
  #:rounds 1)
(define-fit xgb-rf-classifier-fit forest-classifier-parameters
  #:kind classifier
  #:result xgb-classifier-result
  #:rounds 1)

;; Up to the best round, as Python. A gblinear model has only its last round.
(define (rounds-to-use who b)
  (define best (booster-best-iteration b #:who who))
  (if (and best (not (gblinear? b #:who who)))
      (cons 0 (add1 best))
      '(0 . 0)))

(define (predict-with result X unseen-category #:who who #:used [used '()])
  (match-define (estimator-result b features (estimator _ missing _)) result)
  (define predict-rows (if (predicts-in-place? b #:who who) inplace-predict predict))
  (predict-rows b X
                #:ncol (and (flat? X) features)
                #:columns (columns-by-name (subject who "X" '()) (model-names b) X used)
                #:missing missing
                #:unseen-category unseen-category
                #:iteration-range (rounds-to-use who b)
                #:who who))

(define (predict-probabilities result X unseen-category #:who who)
  (map (match-lambda
         [(? list? probabilities) probabilities]
         [probability (list (- 1.0 probability) probability)])
       (predict-with result X unseen-category #:who who)))

(define (several-labels? who b)
  (and (equal? (booster-objective b #:who who) "binary:logistic")
       (> (booster-outputs b #:who who) 1)))

(define (xgb-regressor-predict result X #:unseen-category [unseen-category 'error])
  (predict-with result X unseen-category #:who 'xgb-regressor-predict))

(define (xgb-classifier-predict-proba result X #:unseen-category [unseen-category 'error])
  (predict-probabilities result X unseen-category #:who 'xgb-classifier-predict-proba))

(define (xgb-classifier-predict result X #:unseen-category [unseen-category 'error])
  (define who 'xgb-classifier-predict)
  (define classes (xgb-classifier-result-classes result))
  (define (most-probable row)
    (match-define (cons class _) (argmax cdr (map cons classes row)))
    class)
  (define (each-label row)
    (for/list ([probability (in-list row)])
      (most-probable (list (- 1.0 probability) probability))))
  (map (if (several-labels? who (estimator-result-booster result)) each-label most-probable)
       (predict-probabilities result X unseen-category #:who who)))

;; As Python's `feature_importances_`: a share of the total for each feature, or for a
;; gblinear model of several classes a list of them. The scores leave out features without
;; one, and are asked for by place, as a feature may have any name.
(define (estimator-result-feature-importances result)
  (define who 'feature-importances)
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
  (->result xgb-regressor-result who b (or own (estimator 'regressor +nan.0 #f))))

(define (class-count who b)
  (define objective (booster-objective b #:who who))
  (define outputs (booster-outputs b #:who who))
  (match* (objective outputs)
    [("binary:logistic" _) 2]
    [("multi:softprob" (? (lambda (count) (> count 1)))) outputs]
    [("multi:softprob" _)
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
  (->result xgb-classifier-result who b (or own (estimator 'classifier +nan.0 (range count)))))
