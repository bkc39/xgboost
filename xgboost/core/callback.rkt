#lang racket/base

;; Callbacks: procedures called around training and each round. A round's hook
;; returns #t to stop the training. The hooks of the struct get the log of
;; "evaluation.rkt", whose newest round costs nothing to read; those given to
;; `training-callback` get a history.

(require (only-in racket/file call-with-atomic-output-file)
         (only-in racket/list last)
         (only-in racket/match match match-define)
         (only-in racket/path path-only)
         (only-in "booster.rkt"
                  booster-best-iteration
                  booster-best-score
                  booster-boosted-rounds
                  booster-set-best!
                  booster-set-param!
                  booster-slice
                  gblinear?)
         "evaluation.rkt"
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

;; The hooks of a round share its history: making it takes time in proportion to
;; the rounds so far.
(define histories (make-weak-hasheq))

(define ((given-history hook) model round log)
  (hook model round (hash-ref! histories log (lambda () (log->history log)))))

(define (training-callback #:before-training [before-training void] ;; noqa
                           #:before-iteration [before-iteration void]
                           #:after-iteration [after-iteration void]
                           #:after-training [after-training void])
  (define (round-hook hook)
    (if (eq? hook void) void (given-history hook)))
  (hooks before-training
         (round-hook before-iteration)
         (round-hook after-iteration)
         after-training))

(define (print-scores period)
  (define print-skipped #f)
  (define (before-training _model)
    (set! print-skipped #f))
  (define (after-iteration _model round log)
    (match-define (cons scores _) log)
    (define (print-round)
      (displayln (scores->string round scores)))
    (define due? (zero? (remainder round period)))
    (unless (null? scores)
      (set! print-skipped (and (not due?) print-round))
      (when due?
        (print-round))))
  (define (after-training _model)
    (when print-skipped
      (print-skipped)))
  (hooks before-training void after-iteration after-training))

(define (maximized? metric)
  (and (regexp-match? #rx"^(auc|pre|map|ndcg)" metric) (not (equal? metric "mape"))))

;; The entry of `name`, or the last one without a name.
(define (named-entry kind name entries)
  (cond
    [(null? entries)
     (raise-arguments-error 'early-stopping
                            "there is no metric to go by; training needs evaluation sets")]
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
  (define best #f)
  (define waited 0)
  (define (improves? metric score)
    (cond
      [(not best) #t]
      [(if (eq? maximize? 'auto) (maximized? metric) maximize?) (> (- score min-delta) best)]
      [else (> (- best min-delta) score)]))
  (define (before-training model)
    (when (and save-best? (gblinear? model))
      (raise-arguments-error
       'early-stopping
       "#:save-best? needs a model of trees; the rounds of a gblinear model are not separate"))
    (set! earlier-rounds (booster-boosted-rounds model))
    (set! best #f)
    (set! waited 0))
  (define (after-iteration model round log)
    (define newest (if (null? log) '() (car log)))
    (match-define (cons _set metrics) (named-entry "evaluation set" data-name newest))
    (match-define (cons metric score) (named-entry "metric" metric-name metrics))
    (cond
      [(improves? metric score)
       (set! best score)
       (set! waited 0)
       (booster-set-best! model (+ earlier-rounds round) score)]
      [else (set! waited (add1 waited))])
    (>= waited rounds))
  (define (after-training model)
    (define best-round (and save-best? (booster-best-iteration model)))
    (when best-round
      (define kept (booster-slice model 0 (add1 best-round)))
      (booster-set-best! kept best-round (booster-best-score model))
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
  (define (after-iteration model round _log)
    (booster-set-param! model "learning_rate" (real->double-flonum (rate round))))
  (hooks void void after-iteration void))

(define (training-checkpoint directory
                             #:name [name "model"]
                             #:interval [interval 100])
  (define earlier-rounds 0)
  (define complete-directory #f)
  (define (checkpoint-file round)
    (build-path complete-directory (format "~a_~a.ubj" name (+ earlier-rounds round))))
  (define (before-training model)
    (set! earlier-rounds (booster-boosted-rounds model))
    (set! complete-directory (path->complete-path directory))
    (define parent (path-only (checkpoint-file 0)))
    (unless (directory-exists? parent)
      (raise-arguments-error 'training-checkpoint
                             "the directory does not exist"
                             "directory" (path->string parent))))
  (define (after-iteration model round _log)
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
