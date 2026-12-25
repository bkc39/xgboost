#lang racket/base

;; Cross-validation: one booster for each fold, trained together, round by round, with
;; the loop, the scores and the callbacks of `train`.

(require (only-in polars dataframe series)
         (only-in racket/dict dict-ref in-dict in-dict-keys)
         (only-in racket/list take-right)
         (only-in racket/match match-define)
         (only-in threading ~>)
         (prefix-in foreign: "../foreign.rkt")
         (only-in "booster.rkt" booster-best-iteration booster-best-score)
         (only-in "callback.rkt" built-in-callbacks training-callback-after-training)
         (only-in "dmatrix.rkt" dmatrix)
         (only-in "evaluation.rkt" log->history metric-names)
         (only-in "features.rkt" adopt-features!)
         (only-in "folds.rkt"
                  default-folds
                  fold-test
                  fold-train
                  folds->tests
                  make-folds
                  take-part)
         (only-in "input.rkt" subject)
         (only-in "train.rkt"
                  log-scores!
                  round-procedures
                  run-rounds!
                  set-params!
                  training-params))

(provide cv
         (struct-out cv-result)
         cv-result->dataframe)

(struct cv-result (scores best-iteration best-score folds models) #:transparent)

(define (mean numbers)
  (/ (apply + numbers) (length numbers)))

;; The mean and the standard deviation of the numbers themselves, not of a sample.
(define (mean+deviation numbers)
  (define center (mean numbers))
  (define (squared-distance number)
    (define distance (- number center))
    (* distance distance))
  (cons center (~> (map squared-distance numbers) mean sqrt)))

(define (check-same-names round names other-names fold)
  (unless (equal? names other-names)
    (raise-arguments-error 'cv
                           "#:metric-fn, or a callback, gave the folds different metrics"
                           "metrics of fold 0" names
                           "fold" fold
                           "its metrics" other-names
                           "round" round)))

;; One round's scores of all folds, as those of one booster.
(define (combine round by-fold)
  (match-define (cons first-scores others) by-fold)
  (for ([scores (in-list others)]
        [fold (in-naturals 1)])
    (check-same-names round (metric-names first-scores) (metric-names scores) fold))
  (for/list ([(set metrics) (in-dict first-scores)])
    (cons set
          (for/list ([metric (in-dict-keys metrics)])
            (define scores
              (for/list ([scores (in-list by-fold)])
                (~> scores (dict-ref set) (dict-ref metric))))
            (cons metric (mean+deviation scores))))))

;; A log of pairs as Python's keys, each with a number for each round.
(define (log->scores log)
  (for*/list ([(set metrics) (in-dict (log->history log))]
              [(metric scores) (in-dict metrics)]
              [(statistic of) (in-dict (list (cons "mean" car) (cons "std" cdr)))])
    (cons (string-append set "-" metric "-" statistic) (map of scores))))

(define (cv X
            #:labels [labels #f]
            #:weights [weights #f]
            #:columns [columns #f]
            #:ncol [ncol #f]
            #:missing [missing +nan.0]
            #:params [params '()]
            #:rounds [rounds 10]
            #:folds [given-folds default-folds]
            #:stratified? [stratified? #f]
            #:shuffle? [shuffle? #t]
            #:random-state [random-state 0]
            #:keep-models? [keep-models? #f]
            #:early-stopping-rounds [early-stopping-rounds #f]
            #:maximize? [maximize? 'auto]
            #:verbose-eval [verbose-eval #f]
            #:objective [objective #f]
            #:objective-fn [objective-fn #f]
            #:metric-fn [metric-fn #f]
            #:callbacks [own-callbacks '()]
            #:eta [eta #f]
            #:max-depth [max-depth #f]
            #:num-class [num-class #f]
            #:eval-metric [eval-metric #f]
            #:verbosity [verbosity #f])
  (define s (subject 'cv "X" '()))
  (define data
    (if (foreign:dmatrix? X)
        X
        (dmatrix X
                 #:labels labels
                 #:weights weights
                 #:columns columns
                 #:ncol ncol
                 #:missing missing
                 #:subject s)))
  (define folds
    (make-folds data given-folds
                #:stratified? stratified?
                #:shuffle? shuffle?
                #:random-state random-state))
  (define pairs
    (training-params params objective eta max-depth num-class eval-metric verbosity))
  (define-values (models updates scorers)
    (for/lists (_models _updates _scorers) ([fold (in-list folds)])
      (define dtrain (take-part data (fold-train fold)))
      (define dtest (take-part data (fold-test fold)))
      (define b (foreign:booster-create (list dtrain dtest)))
      (adopt-features! s b dtrain)
      (set-params! b pairs)
      (define-values (update! scores)
        (round-procedures 'cv b dtrain (list (cons "train" dtrain) (cons "test" dtest))
                          #:objective-fn objective-fn
                          #:metric-fn metric-fn
                          #:early-stopping-rounds early-stopping-rounds))
      (values b update! scores)))
  (define log '())
  ;; XGBoost has one source of random numbers, so the folds take turns, as in Python.
  (define (update-all! round)
    (for ([update! (in-list updates)])
      (update! round)))
  (define (scores round)
    (define by-fold
      (for/list ([fold-scores (in-list scorers)])
        (fold-scores round)))
    (for-each log-scores! models by-fold)
    (define combined (combine round by-fold))
    (set! log (cons combined log))
    combined)
  (define callbacks
    (append own-callbacks
            (built-in-callbacks #:verbose-eval verbose-eval
                                #:early-stopping-rounds early-stopping-rounds
                                #:maximize? maximize?)))
  (define stopped?
    (run-rounds! models rounds callbacks #:update! update-all! #:scores scores))
  (define best (booster-best-iteration (car models) #:who 'cv))
  (define best-score (booster-best-score (car models)))
  (for ([callback (in-list callbacks)])
    (unless (void? ((training-callback-after-training callback) models))
      (raise-arguments-error 'cv
                             "#:after-training returned a model; cv has one for each fold"
                             "folds" (length models))))
  (define kept-log
    (if (and stopped? best (< best (length log)))
        (take-right log (add1 best))
        log))
  (cv-result (log->scores kept-log)
             best
             best-score
             (if (list? given-folds) given-folds (folds->tests folds))
             (and keep-models? models)))

(define (cv-result->dataframe result)
  (dataframe (for/list ([(name scores) (in-dict (cv-result-scores result))])
               (series scores #:name name))))
