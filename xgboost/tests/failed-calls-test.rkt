#lang racket/base

;; What XGBoost has kept of a DMatrix after a round or a scoring that failed, or that raised.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list make-list range take)
           rackunit
           (only-in "../core/booster.rkt" booster-set-params!)
           (prefix-in foreign:
                      (only-in "../foreign.rkt"
                               booster-eval-one-iter
                               booster-serialize-to-bytes
                               booster-unserialize-from-bytes!
                               booster-update-one-iter!))
           "../main.rkt"
           (only-in "log-lines.rkt" call-with-log-callback)
           "refusal.rkt")

  (define rows
    (for/list ([i (in-range 24)]) (list i (modulo (* 7 i) 5))))
  (define sides (for/list ([i (in-range 24)]) (modulo (quotient (* 5 i) 3) 2)))
  (define grades (for/list ([i (in-range 24)]) (modulo (* 5 i) 7)))
  (define halves (for/list ([i (in-range 24)]) (/ (modulo i 3) 2)))
  (define quiet '((verbosity . 0) (nthread . 1) (max_depth . 2)))

  (define zeros (make-list 24 0))
  ;; Of two outputs, which no model here has.
  (define wide (map list sides sides))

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

  (test-case "a round that failed before the objective leaves what the one before it kept"
    (define dm (data sides #:group two))
    (define bad (data sides #:group two #:base-margin wide))
    (define b (ranker "rank:ndcg"))
    (booster-update-one-iter! b 0 dm)
    (check-round-fails b 1 bad)
    (dmatrix-set-group! dm six)
    (check-round-refused b 1 dm)
    (dmatrix-set-base-margin! bad zeros)
    (dmatrix-set-group! bad six)
    (check-trains b 1 bad (data sides #:group six #:base-margin zeros)))

  (test-case "a round that failed after the objective keeps its own data"
    (define first-data (data sides #:group two))
    (define last-data (data sides #:group two))
    (define b (ranker "rank:ndcg"))
    (booster-update-one-iter! b 0 first-data)
    (booster-set-params! b '((process_type . "update") (updater . "refresh")))
    (booster-update-one-iter! b 0 first-data)
    (check-update-fails b 1 last-data)
    (booster-set-params! b '((process_type . "default") (updater . "grow_quantile_histmaker")))
    (dmatrix-set-group! last-data six)
    (check-round-refused b 1 last-data)
    (dmatrix-set-group! first-data six)
    (check-trains b 1 first-data (data sides #:group six)))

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

  (test-case "a scoring that failed notes the metrics that came before the failure"
    (define graded (for/list ([i (in-range 24)]) (modulo (* 5 i) 4)))
    ;; aucpr refuses more than two grades.
    (define (after-failure . metrics)
      (define b (apply scoring metrics))
      (define dm (data graded #:group two))
      (check-scoring-fails b dm)
      (dmatrix-set-label! dm sides)
      (values b dm))
    (for ([metric (in-list '("ndcg" "ndcg@3"))])
      (define-values (b dm) (after-failure "aucpr" metric))
      (check-scores b dm (data sides #:group two))
      (dmatrix-set-group! dm six)
      (check-score-refused b "ndcg" dm)
      (define-values (late late-dm) (after-failure metric "aucpr"))
      (check-score-refused late "ndcg" late-dm)
      (dmatrix-set-label! late-dm graded)
      (check-scoring-fails late late-dm)))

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

  (test-case "the sets before the one that failed are scored, and those after it are not"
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
    (check-pair grades sides taken taken))

  (test-case "a set that the model cannot predict is not scored"
    (define b (scoring "ndcg" "cox-nloglik"))
    (define dm (data (range 1 25) #:group two #:base-margin wide))
    (check-scoring-fails b dm)
    (dmatrix-set-base-margin! dm zeros)
    (dmatrix-set-label! dm (map add1 sides))
    (dmatrix-set-group! dm six)
    (check-scores b dm (data (map add1 sides) #:group six #:base-margin zeros)))

  (test-case "a scoring that failed notes the order of the labels only if a Cox metric took it"
    (define others (for/list ([i (in-range 24)]) (modulo i 2)))
    (define (after-failure . metrics)
      (define dm (data grades))
      (check-scoring-fails (apply scoring metrics) dm)
      (dmatrix-set-label! dm others)
      dm)
    (define cox (scoring "cox-nloglik"))
    (check-scores cox (after-failure "map" "cox-nloglik") (data others))
    (define dm (after-failure "cox-nloglik" "map"))
    (check-refused 'read 'booster-eval-one-iter '("has labels in another order of size")
                   (lambda () (score cox dm))))

  (test-case "a Cox round that failed notes the order of the labels only if it came to them"
    (define times (range 1 25))
    (define cox '(objective . "survival:cox"))
    (define dm (data times #:base-margin wide))
    (define b (train (data times) #:rounds 1 #:params (cons cox quiet)))
    (check-round-fails b 1 dm)
    (dmatrix-set-base-margin! dm zeros)
    (dmatrix-set-label! dm (reverse times))
    (check-trains b 1 dm (data (reverse times) #:base-margin zeros))
    (define updating (copy-of b))
    (booster-set-params! updating '((process_type . "update") (updater . "refresh")))
    (for ([round (in-range 2)])
      (booster-update-one-iter! updating round dm))
    (define last-data (data times))
    (check-update-fails updating 2 last-data)
    (dmatrix-set-label! last-data (reverse times))
    (check-refused 'read 'booster-update-one-iter! '("has labels in another order of size")
                   (lambda () (booster-update-one-iter! b 2 last-data)))))
