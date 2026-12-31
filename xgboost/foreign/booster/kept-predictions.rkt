#lang racket/base

;; A booster keeps its predictions for a DMatrix, by OS thread.  XGBoost does not
;; notice that the DMatrix no longer has the base margin in them, or the model the first
;; score.  A round with given gradients adds its tree to them, even if they are not of all
;; the rounds before it.
;;
;; In include/xgboost/cache.h a use drops the DMatrices that are freed, and then, if
;; there are 64 left, all but the newest 31.  A booster has an entry for each one that
;; may be there: from before the native call that adds it until its memory is freed.
;; So XGBoost has dropped nothing as long as there are fewer than 64 live entries, and
;; no use that finds more leaves any predictions that count as complete.
;;
;; Every native call that uses the kept predictions is in `use-predictions!`, and in
;; uninterruptible mode with its entries: no thread may change its OS thread between
;; them, and no other one that shares it may run.

(require (only-in ffi/unsafe make-late-weak-box)
         (only-in ffi/unsafe/atomic
                  call-as-uninterruptible
                  make-uninterruptible-lock
                  uninterruptible-lock-acquire
                  uninterruptible-lock-release)
         (only-in ffi/vector make-f32vector)
         "../error.rkt"
         "../raw/booster.rkt"
         (only-in "../raw/dmatrix.rkt" DMatrix?)
         "../raw/os-thread.rkt"
         "../structs.rkt"
         (only-in "bins.rkt" forget-bins! known-bins? trained-on-known-bins!)
         (only-in "derived.rkt" change-config! change-info!)
         (only-in "learning-rate.rkt" forget-rate! learn-rate! restore-rate!)
         (only-in "output-widths.rkt"
                  booster-save-json-config
                  forget-output-widths!
                  learn-output-width!)
         (only-in "tree-updates.rkt" check-round forget-update! round-done!))

(provide boosted-rounds
         change-params!
         count-version!
         create-booster
         follow-scores!
         forget-predictions!
         forget-scored!
         forget-trained!
         has-model?
         initialized?
         prepare-round!
         replace-model!
         rounds?
         train!
         train-with-gradients!
         use-predictions!)

(define max-kept 64)

;; `margin-changes` is of the DMatrix, and `first-scores` of the booster, when the kept
;; predictions last followed them.  An update of trees, which starts from the first score
;; again, counts as a new one: its rounds would else pass for those before it.  `first-scores`
;; is #f before the first use, which leaves the first predictions, and `complete` unless they
;; are of all the rounds.
(struct entry (handle thread
                      [margin-changes #:mutable]
                      [first-scores #:mutable]
                      [complete #:mutable])
  #:authentic)

;; The booster's `version` and `params` before the use that left the predictions, and
;; how many values they are, or #f if that is not known.
(struct complete (version params size) #:authentic)

(define (live? e)
  (DMatrix? (weak-box-value (entry-handle e))))

;; `entries` is a pair of lists, and the first is empty unless the last look found
;; `max-kept` live ones.  A look stops there, and the next goes on from the same place.
(define (count-live! b)
  (let loop ([rest (car (booster-impl-entries b))]
             [seen (cdr (booster-impl-entries b))]
             [live '()]
             [n 1])
    (cond
      [(and (null? rest) (null? seen)) (set-booster-impl-entries! b (cons '() live))]
      [(null? rest) (loop seen '() live n)]
      [(not (live? (car rest))) (loop (cdr rest) seen live n)]
      [(= n max-kept)
       (set-booster-impl-entries! b (cons rest (append live seen)))
       (count-version! b)]
      [else (loop (cdr rest) seen (cons (car rest) live) (add1 n))])))

(define (count-version! b)
  (set-booster-impl-version! b (add1 (booster-impl-version b))))

(define (thread-entries b dm)
  (hash-ref (booster-impl-uses b) dm #hasheqv()))

(define (find-entry b dm)
  (hash-ref (thread-entries b dm) (os-thread) #f))

;; For uses in several OS threads at once.
(define lock (make-uninterruptible-lock))

(define (enter! b dm)
  (uninterruptible-lock-acquire lock)
  (define found (find-entry b dm))
  (define e
    (or found
        (entry (make-late-weak-box (dmatrix-impl-handle dm))
               (os-thread)
               (dmatrix-impl-margin-changes dm)
               #f
               #f)))
  (define entries (booster-impl-entries b))
  (unless found
    (hash-set! (booster-impl-uses b) dm (hash-set (thread-entries b dm) (entry-thread e) e))
    (set-booster-impl-entries! b (cons (cons e (car entries)) (cdr entries))))
  (unless (and found (null? (car entries)))
    (count-live! b))
  (uninterruptible-lock-release lock)
  e)

;; `raw` returns the status first.  If the predictions that it leaves are of all the
;; rounds, `size` takes its results and returns the number of values, or #f.
(define (use-predictions! b dms raw [size #f])
  (define (use)
    (define version (booster-impl-version b))
    (define params (booster-impl-params b))
    (define entries
      (for/list ([dm (in-list dms)])
        (enter! b dm)))
    (for ([e (in-list entries)]
          #:unless (entry-first-scores e))
      (set-entry-first-scores! e (booster-impl-first-scores b)))
    (define (leave! left)
      (for ([e (in-list entries)])
        (set-entry-complete! e left)))
    (leave! #f)
    (define results (call-with-values raw list))
    (when (and size (status-or-size-ok? (car results)))
      (leave! (complete version params (apply size results))))
    (apply values results))
  (call-as-uninterruptible use))

(define (create-booster cache raw)
  (define (create)
    (define handle (raw))
    (define b (and handle (wrap-booster handle cache)))
    (when b
      (for ([dm (in-list cache)])
        (enter! b dm)))
    b)
  (call-as-uninterruptible create))

(define (behind? b dm)
  (define e (find-entry b dm))
  (and e
       (not (and (= (entry-margin-changes e) (dmatrix-impl-margin-changes dm))
                 (memv (entry-first-scores e) (list #f (booster-impl-first-scores b)))))))

(define (follow-scores! who b dm)
  (define margin-changes (dmatrix-impl-margin-changes dm))
  (define first-scores (booster-impl-first-scores b))
  (define (raw)
    (define status (xgb-booster-refresh-predictions/raw b dm))
    (when (eqv? status xgb-ok)
      (define e (find-entry b dm))
      (set-entry-margin-changes! e margin-changes)
      (set-entry-first-scores! e first-scores))
    status)
  (when (behind? b dm)
    (xgb-check who (use-predictions! b (list dm) raw))))

;; What each round needs before `train!`, which must not deliver log lines.
(define (prepare-round! who b)
  (check-round who b)
  (learn-rate! who b))

;; The status of a round.  Even one that failed may have changed the predictions.
(define (train! b dm raw)
  (count-version! b)
  (define known? (known-bins? b dm))
  (define status (raw))
  (define ok? (eqv? status xgb-ok))
  (round-done! b ok?)
  (unless ok?
    (restore-rate! b)
    (forget-predictions! b))
  (if (and known? ok?)
      (trained-on-known-bins! b dm)
      (forget-bins! b))
  status)

(define (find-complete b dm)
  (define e (find-entry b dm))
  (define found (and e (entry-complete e)))
  (and found
       (= (complete-version found) (booster-impl-version b))
       (not (behind? b dm))
       found))

;; XGBoost adds the rounds that are missing, but for a dart booster it predicts from
;; every tree again, and so puts back those that a prediction for training dropped.
;; The round finds these predictions, although it is not a use: they are the newest,
;; or else there were fewer than 64 before it.
;;
;; `len` is the number of gradients, and `raw` takes the number of outputs.
(define (train-with-gradients! who b dm len raw)
  (define rows (dmatrix-impl-rows dm))
  (when (zero? rows)
    (raise-arguments-error who "a round with given gradients needs rows" "DMatrix" dm))
  (define (check-gradients width)
    (unless (= len (* rows width))
      (raise-arguments-error who
                             "the gradient does not have one value for each row and output"
                             "expected" (* rows width)
                             "given" len
                             "rows" rows
                             "outputs" width)))
  (follow-scores! who b dm)
  (unless (initialized? b)
    (check-gradients (first-output-width who b dm))
    (predict-first! who b dm))
  (unless (rounds? b)
    (forget-output-widths! b))
  (define params (booster-impl-params b))
  (define width (learn-output-width! who b 'margin))
  (check-gradients width)
  (define found (and (rounds? b) (find-complete b dm)))
  (define fits?
    (and found
         (or (= (complete-params found) params) (eqv? (complete-size found) (* width rows)))))
  (define (predict)
    (define-values (status _shape _dim) (predict-margins b dm #f))
    status)
  (define (train-now)
    (train! b dm (lambda () (raw width))))
  (define (train)
    (cond
      [(and fits? (eq? found (find-complete b dm)) (= params (booster-impl-params b)))
       (list (train-now))]
      [else
       (define status (use-predictions! b (list dm) predict))
       (if (status-or-size-ok? status)
           (list (train-now) status)
           (list status))]))
  (prepare-round! who b)
  ;; The last first, as XGBoost has the message of that one only.
  (for ([status (in-list (call-as-uninterruptible train))])
    (xgb-probe who status)))

(define (predict-margins b dm training?)
  (xgb-booster-predict/raw b 'margin 0 0 dm training? (make-f32vector 0)))

;; Only a prediction for training gives a new booster its first score and outputs.
(define (predict-first! who b dm)
  (define (predict)
    (predict-margins b dm #t))
  (xgb-probe who (use-predictions! b (list dm) predict)))

;; What a new booster will have for a row of `dm`, of another one with its parameters:
;; a round that is refused must not have given `b` a first score.
(define (first-output-width who b dm)
  (define config (booster-save-json-config b #:who who))
  (define twin (wrap-booster (xgb-handle who (xgb-booster-create/raw '())) '()))
  (xgb-check who (xgb-booster-load-json-config/raw twin config))
  (predict-first! who twin dm)
  (learn-output-width! who twin 'margin))

;; Without rounds a use of another DMatrix may change the number of outputs, and
;; there are no trees to drop.  An error here is one in the prediction, too.
(define (rounds? b)
  (positive? (boosted-rounds b)))

(define (boosted-rounds b)
  (define-values (status rounds) (xgb-booster-boosted-rounds/raw b))
  (if (eqv? status xgb-ok) rounds 0))

(define (initialized? b)
  (define-values (status features) (xgb-booster-num-feature/raw b))
  (not (and (eqv? status xgb-ok) (zero? features))))

;; `initialized?` sets the parameters up, and XGBoost no longer refuses an objective that it
;; does not know after that, so a booster without a model is not asked.
(define (has-model? b)
  (and (positive? (booster-impl-version b)) (initialized? b)))

;; These too return the status of `raw`.
;; metrics?: whether XGBoost makes the metrics again, as it does the objective.
(define (replace-model! b raw #:metrics? [metrics? #f])
  (define (replace)
    (count-version! b)
    (forget-output-widths! b)
    (forget-rate! b)
    (set-booster-impl-checked! b #f)
    (define status (change-info! b (lambda () (change-config! b raw))))
    (forget-bins! b)
    (when (eqv? status xgb-ok)
      (forget-trained! b)
      (forget-update! b)
      (when metrics?
        (forget-scored! b)))
    status)
  (call-as-uninterruptible replace))

(define (forget-predictions! b)
  (set-booster-impl-first-scores! b (add1 (booster-impl-first-scores b))))

(define (forget-scored! b)
  (set-booster-impl-scored! b (make-weak-hasheq)))

(define (forget-trained! b)
  (set-booster-impl-trained-on! b '())
  (set-booster-impl-rooms! b '(#f)))

;; kind?: whether a booster without rounds may become one of gblinear, which takes no bins, or
;; one with another number of trees in a round.
;; first-score?: whether the base score, or what an objective makes of it, may be another.
(define (change-params! b raw
                        #:outputs? [outputs? #t]
                        #:kind? [kind? #t]
                        #:first-score? [first-score? #t])
  (define (change)
    (set-booster-impl-params! b (add1 (booster-impl-params b)))
    (forget-rate! b #:trees? kind?)
    (when first-score?
      (forget-predictions! b))
    (begin0 (cond
              [outputs?
               (forget-output-widths! b)
               (change-config! b raw)]
              [else (raw)])
            (when kind?
              (forget-bins! b))))
  (call-as-uninterruptible change))
