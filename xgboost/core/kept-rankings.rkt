#lang racket/base

;; XGBoost sorts the queries and labels of a DMatrix once, and does not notice when they
;; change.  A ranking metric keeps the result for the DMatrix, by OS thread, and a ranking
;; objective while it trains on the same one.  "survival:cox" and "cox-nloglik" keep the order
;; of the labels with the DMatrix.  Its next use would score or train the old queries, or end
;; the process: so it is refused, unless what is kept is right for the new ones too.

(require (only-in ffi/vector f32vector->list)
         (only-in racket/list remove-duplicates split-at)
         (only-in racket/match == match match-define)
         (only-in "../foreign.rkt" dmatrix-rows)
         (only-in "../foreign/dmatrix/metadata.rkt"
                  contents
                  dmatrix-contents
                  dmatrix-derived
                  dmatrix-state)
         (only-in "../foreign/raw/os-thread.rkt" os-thread)
         (only-in "../foreign/structs.rkt"
                  booster-impl-scored
                  booster-impl-trained-on
                  dmatrix-impl-risk-order
                  set-booster-impl-trained-on!
                  set-dmatrix-impl-risk-order!)
         (only-in "booster.rkt" debiasing-topk exponential-gain? traits)
         (only-in "input.rkt" refuse))

(provide check-kept-gradients
         check-kept-scores
         note-gradients!
         note-scores!
         ranking)

;; The kind of a ranking metric or objective, or #f.
(define (ranking name)
  (match (regexp-match #rx"^(?:rank:)?(ndcg|map|pre|pairwise)(?:@|-|$)" name)
    [(list _ kind) kind]
    [_ #f]))

(define (risk? name)
  (and (member name '("survival:cox" "cox-nloglik")) #t))

(define (binary? label)
  (or (= label 0) (= label 1)))

(define (degree? label)
  (and (<= 0 label 31) (integer? label)))

(define (sorted-queries bounds labels)
  (for/fold ([sorted '()] [rest labels] #:result sorted)
            ([start (in-list bounds)] [end (in-list (cdr bounds))])
    (define-values (query others) (split-at rest (- end start)))
    (values (cons (sort query >) sorted) others)))

(define (takes-labels? kind b labels)
  (case kind
    [("map" "pre") (andmap binary? labels)]
    [("ndcg") (or (andmap degree? labels) (not (exponential-gain? b)))]
    [else #t]))

;; Whether XGBoost ranked this data: otherwise it raised, and kept nothing.
(define (ranked? kind b dm bounds labels weights)
  (and (= (length labels) (dmatrix-rows dm))
       (memv (length weights) (list 0 (sub1 (length bounds))))
       (takes-labels? kind b labels)))

(define (mean-weight weights)
  (if (null? weights) 1.0 (/ (apply + weights) (length weights))))

;; An objective divides the weights by their mean.
(define (same-mean? old-weights weights)
  (define mean (mean-weight weights))
  (<= (abs (- (mean-weight old-weights) mean)) (* 1e-6 mean)))

;; then, now: states of `dm`. gradients?: whether an objective ranked it, not a metric.
(define (ranks-the-same? kind b dm then now #:gradients? gradients?)
  (match-define (contents bounds
                          (app f32vector->list labels)
                          (app f32vector->list weights))
    (dmatrix-contents dm now))
  (match (dmatrix-contents dm then)
    [#f #f]
    [(contents old-bounds
               (app f32vector->list old-labels)
               (app f32vector->list old-weights))
     (or (not (ranked? kind b dm old-bounds old-labels old-weights))
         (and (equal? old-bounds bounds)
              (or (not gradients?) (same-mean? old-weights weights))
              (or (equal? old-labels labels)
                  (and (takes-labels? kind b labels)
                       (or (not (equal? kind "ndcg"))
                           (equal? (sorted-queries bounds old-labels)
                                   (sorted-queries bounds labels)))))))]))

;; What `dm` was when each kind of metric ranked it for `b`, by kind and OS thread.
(define (scored-states b dm)
  (hash-ref (booster-impl-scored b) dm #hash()))

(define (rankings metrics)
  (remove-duplicates (filter values (map ranking metrics))))

(define (changed-metric b dm kinds)
  (define states (scored-states b dm))
  (define now (dmatrix-state dm))
  (for/first ([kind (in-list kinds)]
              #:do [(define then (hash-ref states (cons kind (os-thread)) #f))]
              #:unless (or (not then)
                           (eq? then now)
                           (ranks-the-same? kind b dm then now #:gradients? #f)))
    kind))

(define (note-rankings! b dm kinds)
  (define states (scored-states b dm))
  (define now (dmatrix-state dm))
  (define (key kind)
    (cons kind (os-thread)))
  (unless (for/and ([kind (in-list kinds)]) (eq? (hash-ref states (key kind) #f) now))
    (hash-set! (booster-impl-scored b)
               dm
               (for/fold ([states states]) ([kind (in-list kinds)])
                 (hash-set states (key kind) now)))))

;; sorted: the state of the labels that XGBoost sorted. checked: the last one that their order
;; is right for.
(struct risk-order (sorted checked) #:authentic)

;; The labels without their signs, or #f.
(define (risk-times dm state)
  (match (dmatrix-contents dm state)
    [(contents _ labels _) (map abs (f32vector->list labels))]
    [_ #f]))

;; XGBoost sorts them again if there are more or fewer.
(define (sorts-again? dm sorted now)
  (define old (risk-times dm sorted))
  (and old (not (= (length old) (length (risk-times dm now))))))

(define (same-order? dm sorted now)
  (define old (risk-times dm sorted))
  (and old
       (for/fold ([last 0] #:result (and last #t))
                 ([times (in-list (sort (map cons old (risk-times dm now)) < #:key car))]
                  #:break (not last))
         (define time (cdr times))
         (and (<= last time) time))))

(define (risk-order-changed? dm)
  (match (dmatrix-impl-risk-order dm)
    [(risk-order sorted checked)
     (define now (dmatrix-state dm))
     (not (or (eq? checked now) (sorts-again? dm sorted now) (same-order? dm sorted now)))]
    [_ #f]))

(define (note-risk-order! dm)
  (define now (dmatrix-state dm))
  (match (dmatrix-impl-risk-order dm)
    [(risk-order sorted checked)
     (unless (eq? checked now)
       (define first-use (if (sorts-again? dm sorted now) now sorted))
       (set-dmatrix-impl-risk-order! dm (risk-order first-use now)))]
    [_ (set-dmatrix-impl-risk-order! dm (risk-order now now))]))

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

;; metrics: the names of those that score `dm`.
(define (check-kept-scores s b dm metrics)
  (define kinds (rankings metrics))
  (define metric (and (pair? kinds) (changed-metric b dm kinds)))
  (when metric
    (refuse s (format kept-queries metric)))
  (when (and (ormap risk? metrics) (risk-order-changed? dm))
    (refuse s kept-order)))

;; Keeps the state of `dm` for the scoring that comes next.
(define (note-scores! b dm metrics)
  (define kinds (rankings metrics))
  (when (pair? kinds)
    (note-rankings! b dm kinds))
  (when (ormap risk? metrics)
    (note-risk-order! dm)))

;; dm: XGBoost knows it by its address, which another one would get if it were not kept.
;; places: the most rows, and the most places of a query, that lambdarank_unbiased has room
;; for, a pair, or #f. They are those of the first round.
(struct trained-on (objective dm state places) #:authentic)

(define (last-training b objective)
  (match (booster-impl-trained-on b)
    [(and last (trained-on (== objective) _ _ _)) last]
    [_ #f]))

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

;; t: the traits of `b`, whose objective gives the gradients.
(define (check-kept-gradients s b dm t)
  (match-define (traits objective _ _ _ debiased _) t)
  (match (last-training b objective)
    [(trained-on _ last-dm then places)
     (define now (dmatrix-state dm))
     (unless (or (not (eq? last-dm dm))
                 (eq? then now)
                 (ranks-the-same? (ranking objective) b dm then now #:gradients? #t))
       (refuse s (format kept-gradients objective)))
     (unless (or (not places) (not debiased) (places-fit? dm debiased places))
       (refuse s kept-places))]
    [_ (void)])
  (when (and (risk? objective) (risk-order-changed? dm))
    (refuse s kept-order)))

;; Keeps the state of `dm` for the round that comes next.
(define (note-gradients! b dm t)
  (match-define (traits objective _ _ _ debiased _) t)
  (define (note-ranking)
    (define last (last-training b objective))
    (trained-on objective
                dm
                (dmatrix-state dm)
                (or (and last (trained-on-places last))
                    (and debiased (places-of dm debiased)))))
  (set-booster-impl-trained-on! b (and (ranking objective) (note-ranking)))
  (when (risk? objective)
    (note-risk-order! dm)))
