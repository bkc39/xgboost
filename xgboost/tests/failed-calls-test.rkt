#lang racket/base

;; What XGBoost has kept of a DMatrix after a round or a scoring that failed, or that raised.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in compiler/find-exe find-exe)
           (only-in racket/list make-list range take)
           racket/runtime-path
           (only-in racket/system system*)
           rackunit
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-eval-one-iter
                               booster-serialize-to-bytes
                               booster-unserialize-from-bytes!
                               booster-update-one-iter!))
           "../main.rkt"
           (only-in "fixtures.rkt" call-with-temporary-directory write-program!)
           (only-in "log-lines.rkt" call-with-log-callback)
           "refusal.rkt")

  (define-runtime-path main-file "../main.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))
  (define sides (for/list ([i (in-range 24)]) (modulo (quotient (* 5 i) 3) 2)))
  (define grades (for/list ([i (in-range 24)]) (modulo (* 5 i) 7)))
  (define halves (for/list ([i (in-range 24)]) (/ (modulo i 3) 2)))
  (define quiet '((verbosity . 0) (nthread . 1) (max_depth . 2)))

  (define zeros (make-list 24 0))
  ;; Of two outputs, which no model here has.
  (define wide (map list sides sides))
  (define times (range 1 25))

  (define two '(12 12))
  (define six '(4 4 4 4 4 4))

  (define (data labels #:group [sizes #f] #:base-margin [margins #f])
    (dmatrix rows #:labels labels #:group sizes #:base-margin margins))

  (define (new-booster . params)
    (define b (booster))
    (booster-set-params! b (append params quiet))
    b)

  (define (ranker objective . params)
    (apply new-booster (cons 'objective objective) params))

  (define (scoring . metrics)
    (train (data sides) #:rounds 1 #:params quiet #:eval-metric metrics))

  (define (score b . dms)
    (booster-eval-one-iter b 0
                           (for/list ([dm (in-list dms)]
                                      [name (in-list '("valid" "other"))])
                             (cons name dm))))

  ;; A booster in the state of `b`, for which XGBoost has kept nothing.
  (define (copy-of b)
    (define copy (booster))
    (foreign:booster-unserialize-from-bytes! copy (foreign:booster-serialize-to-bytes b))
    copy)

  ;; same: a new DMatrix with the data of `dm`.
  (define (check-scores b dm same)
    (define expected
      (foreign:booster-eval-one-iter (copy-of b) 0 (list (cons "valid" same))))
    (check-equal? (score b dm) expected))

  (define (check-trains b round dm same)
    (define copy (copy-of b))
    (foreign:booster-update-one-iter! copy round same)
    (booster-update-one-iter! b round dm)
    (check-equal? (booster->model-bytes b) (booster->model-bytes copy)))

  (define (check-failure use!)
    (check-exn #rx"FFI call failed" use!))

  ;; The call fails in XGBoost, and leaves `b` as the call alone does.
  (define (check-fails b use! direct-use!)
    (define copy (copy-of b))
    (check-failure (lambda () (use! b)))
    (check-failure (lambda () (direct-use! copy)))
    (check-equal? (predict b rows) (predict copy rows))
    (check-equal? (foreign:booster-serialize-to-bytes b) (foreign:booster-serialize-to-bytes copy)))

  (define (check-round-fails b round dm)
    (check-fails b
                 (lambda (model) (booster-update-one-iter! model round dm))
                 (lambda (model) (foreign:booster-update-one-iter! model round dm))))

  ;; With process_type "update", a round fails once each tree has had one. A copy of the booster
  ;; begins again.
  (define (check-update-fails b round dm)
    (define before (foreign:booster-serialize-to-bytes b))
    (check-failure (lambda () (booster-update-one-iter! b round dm)))
    (check-equal? (foreign:booster-serialize-to-bytes b) before))

  (define (check-scoring-fails b . dms)
    (define sets
      (for/list ([dm (in-list dms)]) (cons "valid" dm)))
    (check-fails b
                 (lambda (model) (apply score model dms))
                 (lambda (model) (foreign:booster-eval-one-iter model 0 sets))))

  (define (check-round-refused b round dm)
    (check-refused 'read 'booster-update-one-iter! '("than in the last round" "make a new DMatrix")
                   (lambda () (booster-update-one-iter! b round dm))))

  (define (check-order-refused who use!)
    (check-refused 'read who '("has labels in another order of size") use!))

  (define (check-score-refused b metric . dms)
    (check-refused 'read 'booster-eval-one-iter
                   (list (format "when the metric ~a scored it first" metric) "make a new DMatrix")
                   (lambda () (apply score b dms))))

  (test-case "a round that the objective refused leaves what the one before it kept"
    (for* ([objective (in-list '("rank:ndcg" "rank:map"))]
           [change (in-list (list (cons two six) (cons six two)))])
      (define dm (data sides #:group (car change)))
      (define bad (data halves #:group two))
      (define b (ranker objective))
      (booster-update-one-iter! b 0 dm)
      (check-round-fails b 1 bad)
      (dmatrix-set-group! dm (cdr change))
      (check-round-refused b 1 dm)
      (dmatrix-set-label! bad sides)
      (dmatrix-set-group! bad six)
      (check-trains b 1 bad (data sides #:group six))
      (check-trains b 2 dm (data sides #:group (cdr change)))))

  ;; Either `kept` or `last-data`, of two queries, may be what the objective ranked last.
  (define (check-both-noted b round kept last-data)
    (for ([dm (in-list (list kept last-data))])
      (dmatrix-set-group! dm six)
      (check-round-refused b round dm)
      (dmatrix-set-group! dm two))
    (check-trains b round last-data (data sides #:group two)))

  (test-case "a round that failed before or after the objective notes both DMatrices"
    (define first-data (data sides #:group two))
    (define last-data (data sides #:group two #:base-margin wide))
    (define b (ranker "rank:ndcg"))
    (booster-update-one-iter! b 0 first-data)
    (check-round-fails b 1 last-data)
    (dmatrix-set-base-margin! last-data zeros)
    (check-both-noted b 1 first-data last-data)
    (define updating (ranker "rank:ndcg"))
    (define next-data (data sides #:group two))
    (booster-update-one-iter! updating 0 first-data)
    (booster-set-params! updating '((process_type . "update") (updater . "refresh")))
    (booster-update-one-iter! updating 0 first-data)
    (check-update-fails updating 1 next-data)
    (booster-set-params! updating
                         '((process_type . "default") (updater . "grow_quantile_histmaker")))
    (check-both-noted updating 1 first-data next-data))

  (test-case "a round that failed for the labels of an evaluation set notes both DMatrices"
    (define first-data (data sides #:group two))
    (define last-data (data sides #:group two))
    (define valid (data sides #:group two))
    (define b
      (train first-data #:rounds 1 #:evals (list (cons "valid" valid)) #:verbose-eval #f
             #:params (cons '(objective . "rank:ndcg") quiet)))
    (dmatrix-set-label! valid wide)
    (check-failure (lambda () (booster-update-one-iter! b 1 last-data)))
    (dmatrix-set-label! valid sides)
    (check-both-noted b 1 first-data last-data))

  (test-case "lambdarank_unbiased may have made room in a round 0 that failed"
    (define (batch n #:base-margin [margins #f])
      (dmatrix (take rows n) #:labels (take sides n) #:group (make-list (quotient n 4) 4)
               #:base-margin margins))
    (define (check-too-large b n)
      (check-refused 'read 'booster-update-one-iter! '("train on the largest first")
                     (lambda () (booster-update-one-iter! b 0 (batch n)))))
    (define b (ranker "rank:ndcg" '(lambdarank_unbiased . 1)))
    (check-round-fails b 0 (batch 16 #:base-margin (take wide 16)))
    (check-too-large b 24)
    (booster-update-one-iter! b 0 (batch 8))
    (check-too-large b 16)
    (check-pred void? (booster-update-one-iter! b 1 (batch 8))))

  (test-case "a round 1 without a round 0 makes no room for lambdarank_unbiased"
    (define small
      (dmatrix (take rows 8) #:labels (take sides 8) #:group '(4 4)))
    (define b (ranker "rank:ndcg" '(lambdarank_unbiased . 1)))
    (check-round-fails b 1 small)
    (booster-update-one-iter! b 0 (data sides #:group two))
    (booster-update-one-iter! b 1 (data sides #:group '(24)))
    (check-equal? (booster-boosted-rounds b) 2))

  (test-case "the DMatrix that XGBoost knows by its address lives as long as it does"
    (define (live? box)
      (collect-garbage)
      (and (weak-box-value box) #t))
    (define (train-and-drop! b round)
      (define dm (data sides #:group two))
      (booster-update-one-iter! b round dm)
      (make-weak-box dm))
    (define b (ranker "rank:ndcg"))
    (define kept (train-and-drop! b 0))
    (check-true (live? kept))
    (for ([_ (in-range 3)])
      (check-round-fails b 1 (data halves #:group two))
      (check-true (live? kept)))
    (define next (train-and-drop! b 1))
    (check-false (live? kept))
    (check-true (live? next))
    (check-equal? (booster-boosted-rounds b) 2))

  (test-case "a scoring that failed notes every metric"
    (define graded (for/list ([i (in-range 24)]) (modulo (* 5 i) 4)))
    ;; aucpr refuses more than two grades.
    (for ([metrics (in-list '(("aucpr" "ndcg") ("ndcg@3" "aucpr")))])
      (define b (apply scoring metrics))
      (define dm (data graded #:group two))
      (check-scoring-fails b dm)
      (check-scoring-fails b dm)
      (dmatrix-set-label! dm sides)
      (check-score-refused b "ndcg" dm)
      (check-scores b (data sides #:group two) (data sides #:group two))))

  (test-case "a scoring after one that failed settles what is kept"
    (define b (scoring "ndcg"))
    (define dm (data sides #:group two #:base-margin wide))
    (check-scoring-fails b dm)
    (dmatrix-set-base-margin! dm zeros)
    (define (new sizes)
      (data sides #:group sizes #:base-margin zeros))
    (check-scores b dm (new two))
    (dmatrix-set-group! dm six)
    (check-score-refused b "ndcg" dm)
    (dmatrix-set-group! dm two)
    (check-scores b dm (new two)))

  (test-case "a metric that refused the data has kept nothing, or what it had"
    (for ([metric (in-list '("ndcg" "map" "pre@2"))])
      (define b (scoring "rmse" metric))
      (define dm (data halves #:group two))
      (check-scoring-fails b dm)
      (dmatrix-set-label! dm sides)
      (dmatrix-set-group! dm six)
      (check-scores b dm (data sides #:group six))
      (dmatrix-set-group! dm two)
      (check-score-refused b (car (regexp-match #rx"^[a-z]+" metric)) dm)))

  ;; The log goes nowhere, as CI fails a test that writes to the error port.
  (define (make-talkative! b . params)
    (call-with-log-callback void
                            (lambda () (booster-set-params! b (append params '((verbosity . 2)))))))

  (define (talkative-ranker . params)
    (define b (booster))
    (apply make-talkative! b '(objective . "rank:ndcg") '(tree_method . "exact") '(max_depth . 2)
           params)
    b)

  (test-case "a round or a scoring that the log broke off is noted"
    (define (check-breaks-off line use!)
      (define (stop text)
        (when (regexp-match? line text)
          (raise 'stop)))
      (define raised
        (with-handlers ([symbol? values])
          (call-with-log-callback stop use!)))
      (check-equal? raised 'stop))
    (define b (talkative-ranker '(updater . "grow_colmaker,prune")
                                '(eval_metric . "ndcg") '(eval_metric . "ams@0")))
    (define dm (data sides #:group two))
    (check-breaks-off #rx"tree pruning end" (lambda () (booster-update-one-iter! b 0 dm)))
    (check-equal? (booster-boosted-rounds b) 1)
    (define valid (data sides #:group two))
    (check-breaks-off #rx"best-ams-ratio" (lambda () (score b valid)))
    (dmatrix-set-group! dm six)
    (dmatrix-set-group! valid six)
    (check-round-refused b 1 dm)
    (check-score-refused b "ndcg" valid))

  (test-case "what the log changes after a scoring that failed is not taken for what was scored"
    ;; map refuses the grades.
    (define b (scoring "ndcg" "ams@0" "map"))
    (make-talkative! b)
    (define dm (data grades #:group two))
    (define (regroup! text)
      (when (regexp-match? #rx"best-ams-ratio" text)
        (dmatrix-set-group! dm six)))
    (check-failure (lambda () (call-with-log-callback regroup! (lambda () (score b dm)))))
    (check-equal? (dmatrix-group-ptr dm) '(0 4 8 12 16 20 24))
    (check-score-refused b "ndcg" dm))

  (test-case "what the log changes after a round that failed is not taken for what was ranked"
    (define dm (data grades #:group two))
    ;; No updater grows a tree that has grown.
    (define b (talkative-ranker '(updater . "grow_colmaker,prune,grow_colmaker")))
    (define (relabel! text)
      (when (regexp-match? #rx"tree pruning end" text)
        (dmatrix-set-label! dm halves)))
    (check-failure
     (lambda () (call-with-log-callback relabel! (lambda () (booster-update-one-iter! b 0 dm)))))
    (check-equal? (dmatrix-label dm) (map exact->inexact halves))
    (dmatrix-set-label! dm grades)
    (dmatrix-set-group! dm six)
    (check-round-refused b 0 dm))

  (test-case "a scoring that failed notes every set, but for one that the metric refuses"
    (define (check-pair first-labels second-labels check-first check-second)
      (define b (scoring "map"))
      (define first-set (data first-labels #:group two))
      (define second-set (data second-labels #:group two))
      (check-scoring-fails b first-set second-set)
      (for ([dm (in-list (list first-set second-set))]
            [check (in-list (list check-first check-second))])
        (dmatrix-set-label! dm sides)
        (dmatrix-set-group! dm six)
        (check b dm)))
    (define (taken b dm)
      (check-scores b dm (data sides #:group six)))
    (define (refused b dm)
      (check-score-refused b "map" dm))
    (check-pair sides grades refused taken)
    (check-pair grades sides taken refused))

  (test-case "a Cox metric or round that failed may have sorted the labels, or not"
    (define b (scoring "cox-nloglik"))
    (define cox (train (data times) #:rounds 1 #:params (cons '(objective . "survival:cox") quiet)))
    (define (score! dm)
      (score b dm))
    (define (train! dm)
      (booster-update-one-iter! cox 1 dm))
    (define (failed fails? model)
      (define dm (data times #:base-margin wide))
      (fails? model dm)
      (dmatrix-set-base-margin! dm zeros)
      dm)
    (define (check-relabeled dm)
      (dmatrix-set-label! dm (reverse times))
      (check-order-refused 'booster-eval-one-iter (lambda () (score! dm)))
      (check-order-refused 'booster-update-one-iter! (lambda () (train! dm)))
      (dmatrix-set-label! dm times))
    (define scored (failed check-scoring-fails b))
    (check-relabeled scored)
    (check-scores b scored (data times #:base-margin zeros))
    (check-relabeled scored)
    (define trained (failed (lambda (model dm) (check-round-fails model 1 dm)) cox))
    (check-relabeled trained)
    (check-trains cox 1 trained (data times #:base-margin zeros))
    (check-relabeled trained))

  (test-case "a callback for the log that raises leaves all notes, and XGBoost's own error"
    (define (stop _line)
      (raise 'stop))
    (define (check-stops use!)
      (check-equal? (with-handlers ([symbol? values])
                      (call-with-log-callback stop use!))
                    'stop))
    (define b (scoring "cox-nloglik" "ams@0" "ndcg"))
    (make-talkative! b)
    (define (scored labels)
      (define dm (data labels #:group two))
      (call-with-log-callback void (lambda () (score b dm)))
      (dmatrix-set-label! dm labels)
      dm)
    (define first-set (scored times))
    (define second-set (data times #:group two))
    (check-stops (lambda () (score b first-set second-set)))
    (for ([dm (in-list (list first-set second-set))])
      (dmatrix-set-group! dm six)
      (check-score-refused b "ndcg" dm)
      (dmatrix-set-group! dm two)
      (dmatrix-set-label! dm (reverse times))
      (check-order-refused 'booster-eval-one-iter
                           (lambda () (score (scoring "cox-nloglik") dm))))
    (define failing (scoring "cox-nloglik" "ams@0" "aucpr"))
    (make-talkative! failing)
    (define refused (scored times))
    (check-failure (lambda () (call-with-log-callback stop (lambda () (score failing refused)))))
    (define cox (booster))
    (make-talkative! cox '(objective . "survival:cox") '(tree_method . "exact")
                     '(updater . "grow_colmaker,prune"))
    (define dm (data times))
    (for ([round (in-range 2)])
      (check-stops (lambda () (booster-update-one-iter! cox round dm)))
      (dmatrix-set-label! dm times))
    (check-equal? (booster-boosted-rounds cox) 2)
    (dmatrix-set-label! dm (reverse times))
    (check-order-refused 'booster-update-one-iter!
                         (lambda () (booster-update-one-iter! cox 2 dm))))

  ;; The process would end if the callback ran where threads cannot change.
  (test-case "a callback for the log may wait"
    (define body
      `((require (file ,(path->string main-file)))
        (define times ',times)
        (define lines 0)
        (define (wait _line) ;; noqa
          (set! lines (add1 lines))
          (sync (thread (lambda () (sleep 0.01)))))
        (xgboost-register-log-callback! wait)
        (define dm (dmatrix ',rows #:labels times))
        (define params
          '((objective . "survival:cox") (tree_method . "exact") (updater . "grow_colmaker,prune")
            (nthread . 1) (max_depth . 2) (verbosity . 2) (eval_metric . "cox-nloglik")
            (eval_metric . "ams@0")))
        (define b (train dm #:rounds 1 #:params params))
        (define (use!)
          (dmatrix-set-label! dm times)
          (booster-update-one-iter! b 1 dm)
          (dmatrix-set-label! dm times)
          (void (booster-eval-one-iter b 1 (list (cons "valid" dm)))))
        (use!)
        (set! lines 0)
        (use!)
        (printf "~a, ~a rounds\n" (> lines 1) (booster-boosted-rounds b))))
    (define (run dir)
      (define program (build-path dir "wait.rkt"))
      (apply write-program! program body)
      (define printed (open-output-string))
      (define ended?
        (parameterize ([current-output-port printed]
                       [current-error-port printed])
          (system* (find-exe) program)))
      (values ended? (get-output-string printed)))
    (define-values (ended? printed) (call-with-temporary-directory run))
    (check-true ended? printed)
    (check-equal? printed "#t, 3 rounds\n")))
