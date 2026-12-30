#lang racket/base

;; XGBoost sorts the queries and labels of a DMatrix once, and does not notice when they
;; change.  A ranking metric keeps the result for the DMatrix, by OS thread, and a ranking
;; objective while it trains on the same one.  "survival:cox" and "cox-nloglik" keep the order
;; of the labels with the DMatrix.  Its next use would score or train the old queries, or end
;; the process: so it is refused, unless what is kept is right for the new ones too.
;;
;; `keep-gradients!` and `keep-scores!` note what XGBoost keeps, right after each round and
;; scoring.  One that failed may have kept something or not: both are noted until a copy of the
;; booster has shown how far it got.

(require (only-in ffi/unsafe memcpy)
         (only-in ffi/vector f32vector->cpointer f32vector->list f32vector-length)
         (only-in racket/flonum flsingle)
         (only-in racket/list remove-duplicates split-at)
         (only-in racket/match == match match-define struct*)
         (only-in "../foreign.rkt" dmatrix-cols dmatrix-rows)
         (only-in "../foreign/booster/failed-calls.rkt" metrics-tried predicts?)
         (only-in "../foreign/dmatrix/metadata.rkt"
                  contents
                  dmatrix-contents
                  dmatrix-derived
                  dmatrix-label-length
                  dmatrix-state)
         (only-in "../foreign/error.rkt" status-or-size-ok?)
         (only-in "../foreign/raw/os-thread.rkt" os-thread)
         (only-in "../foreign/structs.rkt"
                  booster-impl-scored
                  booster-impl-trained-on
                  dmatrix-impl-risk-order
                  set-booster-impl-checked!
                  set-booster-impl-trained-on!
                  set-dmatrix-impl-risk-order!
                  trained-on
                  trained-on-places
                  trained-on?)
         (only-in "booster.rkt"
                  booster-num-feature
                  booster-objective
                  booster-outputs
                  debiasing-topk
                  traits
                  traits-gains
                  traits-metrics)
         (only-in "input.rkt" refuse))

(provide check-kept-gradients
         check-kept-scores
         keep-gradients!
         keep-scores!
         next-training
         ranking)

;; The kind of a ranking metric or objective, or #f.
(define (ranking name)
  (match (regexp-match #rx"^(?:rank:)?(ndcg|map|pre|pairwise)(?:@|-|$)" name)
    [(list _ kind) kind]
    [_ #f]))

(define (risk? name)
  (and (member name '("survival:cox" "cox-nloglik")) #t))

;; XGBoost takes labels this far from a whole number.
(define tolerance (flsingle 1e-6))

(define (binary? label)
  (or (< (abs label) tolerance) (< (abs (- label 1)) tolerance)))

(define (degree? label)
  (and (<= 0 label) (< label 32) (<= (- label (floor label)) tolerance)))

;; gains: the `traits-gains` of the metrics of that kind, or that of the objective. With "1" a
;; label counts as the whole number below it.
(define (takes-labels? kind gains labels)
  (case kind
    [("map" "pre") (andmap binary? labels)]
    [("ndcg") (or (not (member "1" gains)) (andmap degree? labels))]
    [else #t]))

(define (degrees gains labels)
  (if (member "0" gains) labels (map truncate labels)))

(define (sorted-queries bounds labels)
  (for/fold ([sorted '()] [rest labels] #:result sorted)
            ([start (in-list bounds)] [end (in-list (cdr bounds))])
    (define-values (query others) (split-at rest (- end start)))
    (values (cons (sort query >) sorted) others)))

(define (mean-weight weights)
  (if (null? weights) 1.0 (/ (apply + weights) (length weights))))

;; An objective divides the weights by their mean.
(define (same-mean? old-weights weights)
  (define mean (mean-weight weights))
  (<= (abs (- (mean-weight old-weights) mean)) (* 1e-6 mean)))

(define (float-bytes v)
  (define size (* 4 (f32vector-length v)))
  (define copy (make-bytes size))
  (memcpy copy (f32vector->cpointer v) size)
  copy)

(define (same-floats? a b)
  (bytes=? (float-bytes a) (float-bytes b)))

;; then, now: states of `dm`. gradients?: whether an objective ranked it, not a metric.
(define (ranks-the-same? kind gains dm then now #:gradients? gradients?)
  (match-define (contents bounds labels weights) (dmatrix-contents dm now))
  (define (same-order? old-labels)
    (define new (f32vector->list labels))
    (define (sorted labels)
      (sorted-queries bounds (degrees gains labels)))
    (and (takes-labels? kind gains new)
         (or (not (equal? kind "ndcg"))
             (equal? (sorted (f32vector->list old-labels)) (sorted new)))))
  (match (dmatrix-contents dm then)
    [#f #f]
    [(contents old-bounds old-labels old-weights)
     (and (equal? old-bounds bounds)
          (or (not gradients?)
              (same-floats? old-weights weights)
              (same-mean? (f32vector->list old-weights) (f32vector->list weights)))
          (or (same-floats? old-labels labels) (same-order? old-labels)))]))

;; Whether XGBoost ranks data that it can predict, for one output, and does not refuse it.
(define (ranks? kind gains dm outputs)
  (match-define (contents bounds labels weights) (dmatrix-contents dm (dmatrix-state dm)))
  (and (= outputs 1)
       (= (f32vector-length labels) (dmatrix-rows dm))
       (memv (f32vector-length weights) (list 0 (sub1 (length bounds))))
       (takes-labels? kind gains (f32vector->list labels))))

;; What `dm` was when a kind of metric ranked it for `b`, and the gains of its metrics then.
(struct ranked (state gains) #:authentic)

;; Lists of `ranked` by kind and OS thread, any of which XGBoost may have kept.
(define (scored-states b dm)
  (hash-ref (booster-impl-scored b) dm #hash()))

(define (rankings metrics)
  (remove-duplicates (filter values (map ranking metrics))))

(define (kind-gains kind gains)
  (if (equal? kind "ndcg") gains '(#f)))

;; A metric ranks again if its gain is another one. A booster only gets more metrics.
(define (ranks-again? then gains)
  (for/and ([old (in-list (ranked-gains then))]
            [new (in-list gains)])
    (not (equal? old new))))

(define (changed-metric b dm kinds all-gains)
  (define states (scored-states b dm))
  (define now (dmatrix-state dm))
  (define (right? kind then)
    (define gains (kind-gains kind all-gains))
    (or (eq? (ranked-state then) now)
        (ranks-again? then gains)
        (ranks-the-same? kind gains dm (ranked-state then) now #:gradients? #f)))
  (for/first ([kind (in-list kinds)]
              #:unless (for/and ([then (in-list (hash-ref states (cons kind (os-thread)) '()))])
                         (right? kind then)))
    kind))

;; certain?: whether XGBoost surely ranked `dm` for each of `kinds`.
(define (add-rankings states dm kinds all-gains #:certain? certain?)
  (define now (dmatrix-state dm))
  (for/fold ([states states]) ([kind (in-list kinds)])
    (define key (cons kind (os-thread)))
    (define gains (kind-gains kind all-gains))
    (match (hash-ref states key '())
      [(list (ranked (== now eq?) (== gains))) states]
      [old (hash-set states key (cons (ranked now gains) (if certain? '() old)))])))

(define (set-scored-states! b dm states)
  (unless (eq? states (scored-states b dm))
    (hash-set! (booster-impl-scored b) dm states)))

;; sorted: the state of the labels that XGBoost sorted. checked: the last one that their order
;; is right for. ties?: whether equal labels are in the order of the rows too.
(struct risk-order (sorted checked ties?) #:authentic)

;; The labels without their signs, or #f.
(define (risk-times dm state)
  (match (dmatrix-contents dm state)
    [(contents _ labels _) (map abs (f32vector->list labels))]
    [_ #f]))

;; XGBoost sorts them again if there are more or fewer.
(define (sorts-again? dm sorted now)
  (define old (risk-times dm sorted))
  (and old (not (= (length old) (length (risk-times dm now))))))

(define (same-order? dm sorted now ties?)
  (define old (risk-times dm sorted))
  (define (rows)
    (sort (map list old (risk-times dm now) (build-list (length old) values)) < #:key car))
  (and old
       (for/fold ([last-time 0] [last-row -1] #:result (and last-time #t))
                 ([row (in-list (rows))]
                  #:break (not last-time))
         (match-define (list _ time index) row)
         (values (and (or (< last-time time)
                          (and (= last-time time) (or (not ties?) (< last-row index))))
                      time)
                 index))))

;; ties?: whether the order of equal labels counts, as it does for the objective.
(define (risk-order-changed? dm #:ties? ties?)
  (match (dmatrix-impl-risk-order dm)
    [(risk-order sorted checked checked-ties?)
     (define now (dmatrix-state dm))
     (not (or (and (eq? checked now) (or checked-ties? (not ties?)))
              (sorts-again? dm sorted now)
              (same-order? dm sorted now ties?)))]
    [_ #f]))

(define (note-risk-order! dm #:ties? ties?)
  (define now (dmatrix-state dm))
  (match (dmatrix-impl-risk-order dm)
    [(risk-order sorted checked checked-ties?)
     (unless (and (eq? checked now) (or checked-ties? (not ties?)))
       (define again? (sorts-again? dm sorted now))
       (set-dmatrix-impl-risk-order! dm (risk-order (if again? now sorted) now (or again? ties?))))]
    [_ (set-dmatrix-impl-risk-order! dm (risk-order now now #t))]))

(define kept-queries
  (string-append "has other queries or labels than when the metric ~a scored it first, and "
                 "XGBoost would go by the old ones; make a new DMatrix"))

(define kept-order
  (string-append "has labels in another order of size than when a Cox metric or objective used "
                 "it first, and XGBoost would go by the old one; make a new DMatrix"))

(define kept-gradients
  (string-append "has other queries, labels or weights than in the last round, and the objective "
                 "~a would go by the old ones; make a new DMatrix"))

(define kept-places
  (string-append "has more rows, or a longer query, than that of the first round, for which "
                 "lambdarank_unbiased made room; train on the largest first"))

;; t: the traits of `b`, whose metrics score `dm`.
(define (check-kept-scores s b dm t)
  (match-define (struct* traits ([metrics metrics] [gains gains])) t)
  (define kinds (rankings metrics))
  (define metric (and (pair? kinds) (changed-metric b dm kinds gains)))
  (when metric
    (refuse s (format kept-queries metric)))
  (when (and (ormap risk? metrics) (risk-order-changed? dm #:ties? #f))
    (refuse s kept-order)))

;; use: gets a procedure for the status of a native call, to call right after it. note!: gets
;; whether that failed. settle!: notes what a call that failed has kept; if that cannot be
;; known, what `note!` has noted stays.
(define (call-with-notes use #:note note! #:settle settle!)
  (define failed? #f)
  (define (after! status)
    (set! failed? (not (status-or-size-ok? status)))
    (note! failed?))
  (define (settle-and-raise e)
    (with-handlers ([exn:fail? void])
      (parameterize-break #f
        (settle!)))
    (raise e))
  (with-handlers ([(lambda (_e) failed?) settle-and-raise])
    (use after!)))

;; What to restore for `dm` if a call has kept nothing. now: its state before the call, as a
;; callback for the log may change it after that.
(struct notes (dm now states order) #:authentic)

(define (unchanged? n)
  (eq? (notes-now n) (dmatrix-state (notes-dm n))))

;; score!: scores `dms` with the metrics of `t`, and gives the status to its argument.
(define (keep-scores! who b dms t score!)
  (define metrics (traits-metrics t))
  (define kinds (rankings metrics))
  (define risk-metric? (ormap risk? metrics))
  (if (or (pair? kinds) risk-metric?)
      (keep-rankings! who b dms kinds (traits-gains t) score! #:risk-metric? risk-metric?)
      (score! void)))

(define (keep-rankings! who b dms kinds gains score! #:risk-metric? risk-metric?)
  (define before
    (for/list ([dm (in-list dms)])
      (notes dm (dmatrix-state dm) (scored-states b dm) (dmatrix-impl-risk-order dm))))
  (define (note-order! dm)
    (note-risk-order! dm #:ties? #f))
  (define (note! failed?)
    (for ([dm (in-list dms)])
      (define states (scored-states b dm))
      (set-scored-states! b dm (add-rankings states dm kinds gains #:certain? (not failed?)))
      (when risk-metric?
        (note-order! dm))))
  (define (settle!)
    (define tried (and (andmap unchanged? before) (metrics-tried who b dms)))
    (define outputs (booster-outputs b #:who who))
    (define (settle-matrix! dm tried)
      (match-define (cons passed failed) tried)
      (define names (map metric-name passed))
      (define failed-kind (and failed (ranking (metric-name failed))))
      (define kept?
        (and failed-kind (ranks? failed-kind (list (metric-gain failed)) dm outputs)))
      (define kinds (rankings (if kept? (cons failed-kind names) names)))
      (set-scored-states! b dm (add-rankings (scored-states b dm) dm kinds gains #:certain? #t))
      (when (ormap risk? names)
        (note-order! dm)))
    (when tried
      (for ([n (in-list before)])
        (set-scored-states! b (notes-dm n) (notes-states n))
        (set-dmatrix-impl-risk-order! (notes-dm n) (notes-order n)))
      (for ([dm (in-list dms)]
            [tried (in-list tried)])
        (settle-matrix! dm tried))))
  (call-with-notes score! #:note note! #:settle settle!))

(define (metric-name metric)
  (hash-ref metric 'name))

(define (metric-gain metric)
  (match metric
    [(hash* ['lambdarank_param (hash* ['ndcg_exp_gain gain])]) gain]))

(define (longest-query dm)
  (define (find)
    (match-define (contents bounds _ _) (dmatrix-contents dm (dmatrix-state dm)))
    (for/fold ([longest 0]) ([start (in-list bounds)] [end (in-list (cdr bounds))])
      (max longest (- end start))))
  (dmatrix-derived dm 'longest-query find))

(define (places-of dm debiased)
  (cons (dmatrix-rows dm) (or (debiasing-topk debiased) (min 32 (longest-query dm)))))

(define (places-fit? dm debiased places)
  (match-define (cons rows topk) places)
  (match-define (cons new-rows new-topk) (places-of dm debiased))
  (and (<= new-rows rows) (<= (min new-topk (longest-query dm)) topk)))

(define (params-gains params)
  (list (hash-ref params 'ndcg_exp_gain)))

;; t: the traits of `b`, whose objective gives the gradients.
(define (check-kept-gradients s b dm t)
  (match-define (struct* traits ([objective objective] [debiasing debiased] [ranking params])) t)
  (define now (dmatrix-state dm))
  ;; With other parameters it ranks again.
  (define (right? last-dm then old-params)
    (or (not (eq? last-dm dm))
        (eq? then now)
        (not (equal? old-params params))
        (ranks-the-same? (ranking objective) (params-gains params) dm then now #:gradients? #t)))
  (for ([last (in-list (booster-impl-trained-on b))])
    (match-define (trained-on last-dm then old-params places) last)
    (unless (right? last-dm then old-params)
      (refuse s (format kept-gradients objective)))
    (unless (or (not places) (not debiased) (places-fit? dm debiased places))
      (refuse s kept-places)))
  (when (and (risk? objective) (risk-order-changed? dm #:ties? #t))
    (refuse s kept-order)))

;; What the next round on `dm` will keep: a `trained-on`, 'order for that of the labels, or #f.
(define (next-training b dm t)
  (match-define (struct* traits ([objective objective] [debiasing debiased] [ranking params])) t)
  (cond
    [(ranking objective)
     (define places
       (or (ormap trained-on-places (booster-impl-trained-on b))
           (and debiased (places-of dm debiased))))
     (trained-on dm (dmatrix-state dm) params places)]
    [(risk? objective) 'order]
    [else #f]))

;; next: the `next-training`. train!: trains round `iter`, and gives the status to its argument.
(define (keep-gradients! who b iter dm next train!)
  (define last-kept (booster-impl-trained-on b))
  (define last-order (dmatrix-impl-risk-order dm))
  (define now (dmatrix-state dm))
  (define (note! failed?)
    (if (trained-on? next)
        (set-booster-impl-trained-on! b (cons next (if failed? last-kept '())))
        (note-risk-order! dm #:ties? #t))
    (when failed?
      (set-booster-impl-checked! b #f)))
  ;; What XGBoost checks before the data gets to the objective.
  (define (gets-gradients?)
    (and (= (booster-num-feature b #:who who) (dmatrix-cols dm)) (predicts? who b dm)))
  (define (settle-ranking!)
    (match-define (trained-on _ _ params places) next)
    (define kind (ranking (booster-objective b #:who who)))
    (define outputs (booster-outputs b #:who who))
    (define kept?
      (and (gets-gradients?) (ranks? kind (params-gains params) dm outputs)))
    ;; It makes room in round 0 alone.
    (define room? (or (zero? iter) (ormap trained-on-places last-kept)))
    (define new (trained-on dm now params (and room? places)))
    (set-booster-impl-trained-on! b (if kept? (list new) last-kept)))
  (define (settle-order!)
    (define labels (dmatrix-label-length dm))
    (unless (and (positive? labels)
                 (gets-gradients?)
                 (= labels (* (dmatrix-rows dm) (booster-outputs b #:who who))))
      (set-dmatrix-impl-risk-order! dm last-order)))
  (define (settle!)
    (when (eq? now (dmatrix-state dm))
      (if (trained-on? next) (settle-ranking!) (settle-order!))))
  (if next
      (call-with-notes train! #:note note! #:settle settle!)
      (train! void)))
