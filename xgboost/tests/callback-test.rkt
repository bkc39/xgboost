#lang racket/base

;; Callbacks: the hooks, and those that come with the package.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector->list)
           (only-in racket/dict dict-keys dict-ref dict-set in-dict)
           (only-in racket/file file->bytes)
           (only-in racket/list drop drop-right first last make-list rest take)
           (only-in racket/path file-name-from-path)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "fixtures.rkt"
           "regression-fit.rkt")

  ;; What happens in 3 rounds, in order: the hooks of the callbacks, and the round
  ;; itself as its gradient and its metric, for one set.
  (define (events-with names #:stop-in [stopping '(#f #f #f)])
    (define events '())
    (define (note! . event)
      (set! events (cons event events)))
    (define ((hook name kind) _model round _scores)
      (note! name kind round)
      (equal? (list name kind round) stopping))
    (define (recorder name)
      (training-callback #:before-training (lambda (_model) (note! name 'before-training))
                         #:before-iteration (hook name 'before)
                         #:after-iteration (hook name 'after)
                         #:after-training (lambda (_model) (note! name 'after-training))))
    (define (noted-objective margins dm)
      (note! 'update)
      (values (map - (f32vector->list margins) (dmatrix-label dm))
              (make-list (dmatrix-rows dm) 1.0)))
    (define (noted-metric _predictions _dm)
      (note! 'score)
      (cons "none" 0.0))
    (define model
      (fit #:rounds 3
           #:evals (list (cons "eval" deval))
           #:objective-fn noted-objective
           #:metric-fn noted-metric
           #:callbacks (map recorder names)))
    (values (reverse events) (booster-boosted-rounds model)))

  (define (check-events names stopping rounds expected)
    (define-values (events boosted) (events-with names #:stop-in stopping))
    (check-equal? events expected)
    (check-equal? boosted rounds))

  (define (round-events names round)
    (append (for/list ([name (in-list names)]) (list name 'before round))
            '((update) (score))
            (for/list ([name (in-list names)]) (list name 'after round))))

  (test-case "hooks run in the order of the callbacks, around the round"
    (for ([names (in-list '((one) (one two)))])
      (define (all kind)
        (for/list ([name (in-list names)]) (list name kind)))
      (check-events names #f 3
                    (append (all 'before-training)
                            (round-events names 0)
                            (round-events names 1)
                            (round-events names 2)
                            (all 'after-training)))
      (check-events names '(one after 1) 2
                    (append (all 'before-training)
                            (round-events names 0)
                            (round-events names 1)
                            (all 'after-training)))
      (check-events names '(one before 1) 1
                    (append (all 'before-training)
                            (round-events names 0)
                            (for/list ([name (in-list names)]) (list name 'before 1))
                            (all 'after-training)))))

  (test-case "a hook that stops before round 0 leaves the model without rounds or history"
    (define never (training-callback #:before-iteration (lambda (_model _round _scores) #t)))
    (define model (fit #:rounds 3 #:callbacks (list never)))
    (check-equal? (booster-boosted-rounds model) 0)
    (check-equal? (booster-eval-history model) '())
    (check-equal? (booster-boosted-rounds (fit #:rounds 3 #:evals '() #:callbacks (list never))) 0))

  (test-case "only #t stops: a hook that prints, or returns #f, does not"
    (define printing
      (training-callback #:before-iteration (lambda (_model _round _scores) (displayln "before"))
                         #:after-iteration (lambda (_model round _scores) (printf "~a\n" round))))
    (define (decline _model _round _scores)
      #f)
    (define declining
      (training-callback #:before-iteration decline #:after-iteration decline))
    (define printed (open-output-string))
    (define model
      (parameterize ([current-output-port printed])
        (fit #:rounds 2 #:callbacks (list printing declining))))
    (check-equal? (booster-boosted-rounds model) 2)
    (check-equal? (get-output-string printed) "before\n0\nbefore\n1\n"))

  (test-case "a callback without hooks changes nothing, and before-training may return anything"
    (define silent (fit #:rounds 2))
    (for ([callback (in-list (list (training-callback)
                                   (training-callback #:before-training (lambda (_model) 'any))
                                   (training-callback
                                    #:before-training (lambda (_model) (values 1 2)))))])
      (check-pred training-callback? callback)
      (check-same-model (fit #:rounds 2 #:callbacks (list callback)) silent))
    (check-false (training-callback? void)))

  ;; What the hooks of 4 rounds see, each as a pair of its scores and the model's
  ;; history, and the model.
  (define (seen-with . arguments)
    (define before '())
    (define after '())
    (define finished #f)
    (define (seen model scores)
      (cons scores (booster-eval-history model)))
    (define looking
      (training-callback
       #:before-iteration
       (lambda (model _round scores) (set! before (cons (seen model scores) before)))
       #:after-iteration
       (lambda (model _round scores) (set! after (cons (seen model scores) after)))
       #:after-training
       (lambda (model) (set! finished (booster-eval-history model)))))
    (define model (keyword-apply fit '(#:callbacks #:rounds) (list (list looking) 4) arguments))
    (values (reverse before) (reverse after) finished model))

  (test-case "a hook gets the scores of its round, and the model has those so far"
    (define-values (before after finished model) (seen-with))
    (define history (booster-eval-history model))
    (define (scores-in round)
      (map-scores (lambda (scores) (list-ref scores round)) history))
    (define (first-rounds n)
      (map-scores (lambda (scores) (take scores n)) history))
    (define seen-after
      (for/list ([round (in-range 4)])
        (cons (scores-in round) (first-rounds (add1 round)))))
    (check-equal? (dict-keys (dict-ref history "eval")) '("mae" "rmse"))
    (check-true (flonum? (~> after first car (dict-ref "eval") (dict-ref "rmse"))))
    (check-equal? after seen-after)
    (check-equal? before (cons '(()) (take seen-after 3)))
    (check-equal? finished history))

  (test-case "without evaluation sets a hook gets no scores"
    (define callback
      (training-callback
       #:after-iteration
       (lambda (model _round scores)
         (check-equal? scores '())
         (check-equal? (booster-eval-history model) '()))))
    (check-equal? (booster-eval-history (fit #:rounds 2 #:evals '() #:callbacks (list callback)))
                  '()))

  (test-case "a hook's cost does not grow with the rounds"
    (define (allocated rounds)
      (define nothing (training-callback #:after-iteration (lambda (_model _round _scores) #f)))
      (define (bytes-with callbacks)
        (define start (current-memory-use 'cumulative))
        (fit #:rounds rounds #:callbacks callbacks)
        (- (current-memory-use 'cumulative) start))
      (- (bytes-with (list nothing)) (bytes-with '())))
    (allocated 10)
    (check-true (< (allocated 800) (* 8 (allocated 200)))))

  (test-case "a hook gets the model as it is, and may set its parameters"
    (define seen '())
    (define (look model round _scores)
      (set! seen (cons (list (booster-boosted-rounds model) round) seen)))
    (define shallow
      (training-callback #:before-iteration
                         (lambda (model round _scores)
                           (when (= round 1)
                             (booster-set-param! model 'max-depth 1)))))
    (define model
      (fit #:rounds 2
           #:callbacks (list (training-callback #:before-iteration look #:after-iteration look)
                             shallow)))
    (check-equal? (reverse seen) '((0 0) (1 0) (1 1) (2 1)))
    (check-equal? (for/list ([tree (in-list (booster-dump model))])
                    (length (regexp-match* #rx"leaf=" tree)))
                  '(4 2)))

  (test-case "after-training may replace the model, which keeps the history"
    (define finished '())
    (define (note-finished! model)
      (set! finished (cons (booster-boosted-rounds model) finished)))
    (define (keep-first-two model)
      (booster-slice model 0 2))
    (define model
      (fit #:rounds 4
           #:callbacks (list (training-callback #:after-training note-finished!)
                             (training-callback #:after-training keep-first-two)
                             (training-callback #:after-training note-finished!))))
    (check-equal? (reverse finished) '(4 2))
    (check-equal? (booster-boosted-rounds model) 2)
    (check-equal? (booster-eval-history model) (booster-eval-history (fit #:rounds 4))))

  (define (finish-with model)
    (training-callback #:after-training (lambda (_model) model)))

  (test-case "a model that after-training returns keeps its own history"
    (define own (fit #:rounds 3))
    (define history (booster-eval-history own))
    (check-eq? (fit #:rounds 2 #:callbacks (list (finish-with own))) own)
    (check-equal? (booster-eval-history own) history)
    (define loaded (~> own booster->model-bytes model-bytes->booster))
    (define fitted (fit #:rounds 2 #:callbacks (list (finish-with loaded))))
    (check-eq? fitted loaded)
    (check-equal? (booster-eval-history fitted) (booster-eval-history (fit #:rounds 2))))

  (test-case "after-training may return the model of #:from, which does not change"
    (for ([from (in-list (list (fit #:rounds 3) (fit #:rounds 3 #:evals '())))])
      (define history (booster-eval-history from))
      (define snapshot (booster->bytes from))
      (check-eq? (fit #:rounds 2 #:from from #:callbacks (list (finish-with from))) from)
      (check-equal? (booster-eval-history from) history)
      (check-equal? (booster->bytes from) snapshot)))

  (test-case "an exception, a break or an escape in a hook ends the training, and calls no other"
    (define reference (predictions (fit #:rounds 3) deval))
    (define later '())
    (define (escaping-train leave place)
      (set! later '())
      (define ((leaving kind) . _)
        (when (eq? kind place)
          (leave)))
      (define ((note kind) . _)
        (set! later (cons kind later))
        (void))
      (define (hooks make)
        (training-callback #:before-training (make 'before-training)
                           #:before-iteration (make 'before-iteration)
                           #:after-iteration (make 'after-iteration)
                           #:after-training (make 'after-training)))
      (define (metric-fn . _)
        (when (eq? place 'metric)
          (leave))
        (cons "none" 0.0))
      (fit #:rounds 1 #:metric-fn metric-fn #:callbacks (list (hooks leaving) (hooks note)))
      'finished)
    (define hooks-before
      '((before-training)
        (before-iteration before-training)
        (metric before-iteration before-training)
        (after-iteration before-iteration before-training)
        (after-training after-iteration before-iteration before-training)))
    (for ([(place earlier) (in-dict hooks-before)])
      (define (check-no-later)
        (check-equal? later earlier))
      (with-check-info (['place place])
        (check-equal? (with-handlers ([symbol? values])
                        (escaping-train (lambda () (raise 'raised)) place))
                      'raised)
        (check-no-later)
        (check-exn exn:break?
                   (lambda ()
                     (escaping-train (lambda ()
                                       (break-thread (current-thread))
                                       (sync never-evt))
                                     place)))
        (check-no-later)
        (check-equal? (let/ec escape
                        (escaping-train (lambda () (escape 'escaped)) place))
                      'escaped)
        (check-no-later)
        (check-equal? (f32vector->list (predictions (fit #:rounds 3) deval))
                      (f32vector->list reference)))))

  (test-case "early-stopping as a callback is #:early-stopping-rounds"
    (define by-option (fit #:rounds 200 #:early-stopping-rounds 5))
    (define by-callback (fit #:rounds 200 #:callbacks (list (early-stopping #:rounds 5))))
    (check-same-model by-callback by-option)
    (check-equal? (booster-eval-history by-callback) (booster-eval-history by-option))
    (check-equal? (booster-best-iteration by-callback) (booster-best-iteration by-option))
    (check-equal? (booster-best-score by-callback) (booster-best-score by-option)))

  (test-case "early stopping goes by the set and the metric it is given"
    (define (best-with . arguments)
      (define model
        (fit #:rounds 12 #:callbacks (list (apply by arguments))))
      (values (booster-best-iteration model) (booster-best-score model) model))
    (define (by data-name metric-name)
      (early-stopping #:rounds 100 #:data-name data-name #:metric-name metric-name))
    (for* ([set (in-list '("train" "eval" #f))]
           [metric (in-list '("mae" "rmse" #f))])
      (define-values (round score model) (best-with set metric))
      (define scores (scores-of model (or set "eval") (or metric "rmse")))
      (check-eqv? score (apply min scores))
      (check-eqv? (list-ref scores round) score)))

  (test-case "#:save-best? returns the rounds up to the best"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (define best (booster-best-iteration stopped))
    (for ([from (in-list (list #f (fit #:rounds 4)))])
      (define saved
        (fit #:rounds 200 #:from from #:callbacks (list (early-stopping #:rounds 5 #:save-best? #t))))
      (define kept (booster-slice stopped 0 (add1 best)))
      (check-equal? (booster-boosted-rounds saved) (add1 best))
      (check-equal? (booster-best-iteration saved) best)
      (check-equal? (booster-best-score saved) (booster-best-score stopped))
      (check-equal? (predict saved deval) (predict kept deval))
      (check-equal? (predict saved deval #:iteration-end 'best) (predict saved deval))
      (check-equal? (booster-dump saved) (booster-dump kept))
      (check-equal? (booster-eval-history saved)
                    (map-scores (lambda (scores) (if from (drop scores 4) scores))
                                (booster-eval-history stopped)))
      (check-equal? (booster-cache saved) '())))

  (test-case "without a round there is no best one to save"
    (define saving (early-stopping #:rounds 2 #:save-best? #t))
    (define model (fit #:rounds 0 #:callbacks (list saving)))
    (check-equal? (booster-boosted-rounds model) 0)
    (check-false (booster-best-iteration model)))

  (test-case "without a new round #:save-best? keeps the rounds of #:from"
    (define stopped (fit #:rounds 200 #:early-stopping-rounds 5))
    (define saving (early-stopping #:rounds 5 #:save-best? #t))
    (define never (training-callback #:before-iteration (lambda (_model _round _scores) #t)))
    (check-true (< (add1 (booster-best-iteration stopped)) (booster-boosted-rounds stopped)))
    (for ([rounds (in-list '(0 3))]
          [callbacks (in-list (list (list saving) (list never saving)))])
      (check-same-model (fit #:rounds rounds #:from stopped #:callbacks callbacks) stopped)))

  (test-case "#:save-best? goes by its own metric, whatever else stops the training"
    (define scores '((3.0 . 9.0) (1.0 . 8.0) (2.0 . 7.0) (2.0 . 6.0)))
    (define (fit-with first-callbacks last-callbacks #:patience [patience #f])
      (define left scores)
      (define (metric-fn _predictions _dm)
        (define newest (first left))
        (set! left (rest left))
        (list (cons "first" (car newest)) (cons "second" (cdr newest))))
      (define saving (early-stopping #:rounds 10 #:metric-name "first" #:save-best? #t))
      (fit #:rounds 4
           #:evals (list (cons "eval" deval))
           #:metric-fn metric-fn
           #:early-stopping-rounds patience
           #:callbacks (append first-callbacks (list saving) last-callbacks)))
    (define by-second (early-stopping #:rounds 10 #:metric-name "second"))
    (for ([model (in-list (list (fit-with '() '())
                                (fit-with (list by-second) '())
                                (fit-with '() (list by-second))
                                (fit-with '() '() #:patience 10)))])
      (check-equal? (booster-boosted-rounds model) 2)
      (check-equal? (booster-best-iteration model) 1)
      (check-equal? (booster-best-score model) 1.0))
    (define saving-second (early-stopping #:rounds 10 #:metric-name "second" #:save-best? #t))
    (check-equal? (booster-best-iteration (fit-with '() (list saving-second))) 1)
    (check-equal? (booster-best-iteration (fit-with (list saving-second) '())) 1))

  (test-case "a learning rate takes effect in the next round"
    (define (fit-with rates rounds)
      (fit #:rounds rounds #:callbacks (list (learning-rate-scheduler rates))))
    (define rates '(0.5 0.25 0.125 1/16))
    (define by-list (fit-with rates 4))
    (check-same-model by-list (fit-with (lambda (round) (list-ref rates round)) 4))
    (check-same-model by-list (fit-with (append rates '(0.1 0.1)) 4))
    (define by-hand
      (for/fold ([model (fit #:rounds 1)]) ([rate (in-list '(0.5 0.25 0.125))])
        (fit #:rounds 1 #:from model #:eta rate)))
    (check-same-model by-list by-hand)
    ;; A hook before the round sets the rate of the round itself.
    (define (set-rate model round _scores)
      (booster-set-param! model 'eta (list-ref rates round)))
    (define at-once
      (fit #:rounds 4 #:callbacks (list (training-callback #:before-iteration set-rate))))
    (check-same-model at-once (fit #:rounds 4 #:params (dict-set params 'eta 0.5)
                                   #:callbacks (list (learning-rate-scheduler
                                                      '(0.25 0.125 1/16 1))))))

  (define (files dir)
    (map path->string (directory-list dir)))

  (test-case "a checkpoint is written every so many rounds, and continues"
    (define whole (fit #:rounds 7))
    (call-with-temporary-directory
     (lambda (dir)
       (define checkpointing (training-checkpoint dir #:interval 2))
       (check-same-model (fit #:rounds 7 #:callbacks (list checkpointing)) whole)
       (check-equal? (files dir) '("model_2.ubj" "model_4.ubj" "model_6.ubj"))
       (for ([(name rounds) (in-dict '(("model_2.ubj" . 3) ("model_4.ubj" . 5) ("model_6.ubj" . 7)))])
         (define file (build-path dir name))
         (check-equal? (booster-boosted-rounds (load-model file)) rounds)
         (check-equal? (file->bytes file) (booster->model-bytes (fit #:rounds rounds)))
         (check-same-model (fit #:rounds (- 7 rounds) #:from file) whole)))))

  (test-case "a checkpoint's name counts the earlier rounds"
    (call-with-temporary-directory
     (lambda (dir)
       (define checkpointing (training-checkpoint dir #:name "run-1" #:interval 1))
       (fit #:rounds 3 #:from (fit #:rounds 4) #:callbacks (list checkpointing))
       (check-equal? (files dir) '("run-1_5.ubj" "run-1_6.ubj"))
       (check-equal? (booster-boosted-rounds (load-model (build-path dir "run-1_6.ubj"))) 7))))

  (test-case "checkpoints go to the directory that is current when training starts"
    (define checkpointing (training-checkpoint "out" #:interval 1))
    (call-with-temporary-directory
     (lambda (dir)
       (define (leave-directory _model _round _scores)
         (current-directory (find-system-path 'temp-dir))
         (void))
       (make-directory (build-path dir "out"))
       (parameterize ([current-directory dir])
         (fit #:rounds 3
              #:callbacks (list (training-callback #:before-iteration leave-directory)
                                checkpointing)))
       (check-equal? (files (build-path dir "out")) '("model_1.ubj" "model_2.ubj")))))

  (test-case "a checkpoint that cannot be written leaves the older file whole"
    (call-with-temporary-directory
     (lambda (dir)
       (define checkpointing (training-checkpoint dir #:interval 1))
       (fit #:rounds 2 #:callbacks (list checkpointing))
       (define file (build-path dir "model_1.ubj"))
       (define older (file->bytes file))
       (define (deny _who path access)
         (when (and path
                    (memq 'write access)
                    (~> path file-name-from-path path->string (regexp-match? #rx"^rkt" _)))
           (raise 'denied)))
       (check-equal? (with-handlers ([symbol? values])
                       (parameterize ([current-security-guard
                                       (make-security-guard (current-security-guard) deny void)])
                         (fit #:rounds 2 #:eta 0.9 #:callbacks (list checkpointing))))
                     'denied)
       (check-equal? (file->bytes file) older))))

  (test-case "a callback starts anew with each training"
    (define (check-reusable callback)
      (define (fit-from from)
        (fit #:rounds 8 #:from from #:callbacks (list callback)))
      (define first-model (fit-from #f))
      (fit-from (fit #:rounds 3))
      (define again (fit-from #f))
      (check-same-model again first-model)
      (check-equal? (booster-best-iteration again) (booster-best-iteration first-model))
      (check-equal? (booster-best-score again) (booster-best-score first-model)))
    (check-reusable (early-stopping #:rounds 2 #:maximize? #t))
    (check-reusable (early-stopping #:rounds 2 #:save-best? #t))
    (check-reusable (learning-rate-scheduler (lambda (round) (/ 1.0 (+ 2 round)))))
    (call-with-temporary-directory
     (lambda (dir)
       (check-reusable (training-checkpoint dir #:interval 3))
       (check-equal? (files dir)
                     '("model_3.ubj" "model_6.ubj" "model_9.ubj")))))

  (test-case "the examples of the reference and the guide"
    (define (rate round)
      (* 0.3 (expt 0.99 round)))
    (define (set-rate model round _scores)
      (booster-set-param! model 'eta (rate round)))
    (define late (fit #:rounds 5 #:callbacks (list (learning-rate-scheduler rate))))
    (define at-once
      (fit #:rounds 5 #:callbacks (list (training-callback #:before-iteration set-rate))))
    (check-not-equal? (predict late deval) (predict at-once deval))

    (define own
      (training-callback
       #:after-iteration
       (lambda (_model _round scores)
         (~> scores (dict-ref "eval") (dict-ref "rmse") (< 1.2)))))
    (define model (fit #:rounds 200 #:callbacks (list own)))
    (define scores (scores-of model "eval" "rmse"))
    (check-true (< (last scores) 1.2))
    (check-true (andmap (lambda (score) (>= score 1.2)) (drop-right scores 1)))))
