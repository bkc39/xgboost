#lang racket/base

;; Callbacks: procedures called around training and each round. A round's hook gets
;; the scores of one round, and returns #t to stop the training. The model of `cv` is
;; the list of its folds' boosters.

(require (only-in racket/file call-with-atomic-output-file)
         (only-in racket/list last)
         (only-in racket/match match-define)
         (only-in "booster.rkt"
                  booster-boosted-rounds
                  booster-set-best!
                  booster-set-param!
                  booster-slice
                  gblinear?)
         (only-in "evaluation.rkt" scores->string)
         (only-in "persist.rkt" booster->model-bytes))

(provide built-in-callbacks
         early-stopping
         learning-rate-scheduler
         print-scores
         training-callback
         training-callback?
         training-callback-after-iteration
         training-callback-after-training
         training-callback-before-iteration
         training-callback-before-training
         training-checkpoint)

(struct training-callback (before-training before-iteration after-iteration after-training)
  #:constructor-name hooks
  #:omit-define-syntaxes)

(define (training-callback #:before-training [before-training void] ;; noqa
                           #:before-iteration [before-iteration void]
                           #:after-iteration [after-iteration void]
                           #:after-training [after-training void])
  (hooks before-training before-iteration after-iteration after-training))

(define (boosters model)
  (if (list? model) model (list model)))

(define (refuse-folds who message model)
  (when (list? model)
    (raise-arguments-error who message "folds" (length model))))

(define (print-scores period)
  (define print-skipped #f)
  (define (before-training _model)
    (set! print-skipped #f))
  (define (after-iteration _model round scores)
    (define (print-round)
      (displayln (scores->string round scores)))
    (cond
      [(null? scores) (void)]
      [(zero? (remainder round period))
       (set! print-skipped #f)
       (print-round)]
      [else (set! print-skipped print-round)]))
  (define (after-training _model)
    (when print-skipped
      (print-skipped)))
  (hooks before-training void after-iteration after-training))

(define (maximized? metric)
  (and (regexp-match? #rx"^(ams@|auc|interval-regression-accuracy|map|ndcg|pre)" metric)
       (not (equal? metric "mape"))))

(define (named-entry kind name entries)
  (cond
    [(null? entries)
     (raise-arguments-error 'early-stopping
                            "there is no metric to go by; training needs evaluation sets and a metric")]
    [(not name) (last entries)]
    [(assoc name entries)]
    [else
     (raise-arguments-error 'early-stopping
                            (format "there is no ~a of this name" kind)
                            "name" name
                            "those there are" (map car entries))]))

;; The first score is the best, even NaN, which no score improves on.
(define (early-stopping #:rounds rounds
                        #:data-name [data-name #f]
                        #:metric-name [metric-name #f]
                        #:maximize? [maximize? 'auto]
                        #:min-delta [min-delta 0]
                        #:save-best? [save-best? #f])
  (define earlier-rounds 0)
  (define best-round #f)
  (define best-score #f)
  (define waited 0)
  (define (improves? metric score)
    (cond
      [(not best-score) #t]
      [(if (eq? maximize? 'auto) (maximized? metric) maximize?) (> (- score min-delta) best-score)]
      [else (> (- best-score min-delta) score)]))
  (define (before-training model)
    (when save-best?
      (refuse-folds 'early-stopping
                    "#:save-best? is for train; cv has a model for each fold"
                    model))
    (when (and save-best? (gblinear? model #:who 'early-stopping))
      (raise-arguments-error
       'early-stopping
       "#:save-best? needs a model of trees; the rounds of a gblinear model are not separate"))
    (set! earlier-rounds (booster-boosted-rounds (car (boosters model))))
    (set! best-round #f)
    (set! best-score #f))
  (define (after-iteration model round scores)
    (match-define (cons _set metrics) (named-entry "evaluation set" data-name scores))
    (match-define (cons metric (or (cons score _) score))
      (named-entry "metric" metric-name metrics))
    (cond
      [(improves? metric score)
       (set! best-round (+ earlier-rounds round))
       (set! best-score score)
       (set! waited 0)
       (for ([b (in-list (boosters model))])
         (booster-set-best! b best-round best-score))]
      [else (set! waited (add1 waited))])
    (>= waited rounds))
  (define (after-training model)
    (when (and save-best? best-round (< best-round (booster-boosted-rounds model)))
      (define kept (booster-slice model 0 (add1 best-round)))
      (booster-set-best! kept best-round best-score)
      kept))
  (hooks before-training void after-iteration after-training))

(define (learning-rate-scheduler rates)
  (define (rate round)
    (cond
      [(procedure? rates) (rates round)]
      [(< round (length rates)) (list-ref rates round)]
      [else
       (raise-arguments-error 'learning-rate-scheduler
                              "the list has no rate for this round"
                              "round" round
                              "rates" (length rates))]))
  (define (before-iteration model round _scores)
    (define new-rate (rate round))
    (for ([b (in-list (boosters model))])
      (booster-set-param! b "learning_rate" new-rate)))
  (hooks void before-iteration void void))

(define (training-checkpoint directory
                             #:name [name "model"]
                             #:interval [interval 100])
  (define earlier-rounds 0)
  (define complete-directory #f)
  (define (checkpoint-file round)
    (build-path complete-directory (format "~a_~a.ubj" name (+ earlier-rounds round))))
  (define (before-training model)
    (refuse-folds 'training-checkpoint
                  "checkpoints are for train; cv has a model for each fold"
                  model)
    (set! earlier-rounds (booster-boosted-rounds model))
    (set! complete-directory (path->complete-path directory))
    (unless (directory-exists? complete-directory)
      (raise-arguments-error 'training-checkpoint
                             "the directory does not exist"
                             "directory" (path->string complete-directory))))
  (define (after-iteration model round _scores)
    (when (and (positive? round) (zero? (remainder round interval)))
      (define model-bytes (booster->model-bytes model))
      (call-with-atomic-output-file (checkpoint-file round)
                                    (lambda (port _temporary)
                                      (write-bytes model-bytes port)))
      (void)))
  (hooks before-training void after-iteration void))

(define (built-in-callbacks #:verbose-eval verbose-eval
                            #:early-stopping-rounds early-stopping-rounds
                            #:maximize? maximize?)
  (append (if verbose-eval
              (list (print-scores (if (eq? verbose-eval #t) 1 verbose-eval)))
              '())
          (if early-stopping-rounds
              (list (early-stopping #:rounds early-stopping-rounds #:maximize? maximize?))
              '())))
