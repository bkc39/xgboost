#lang racket/base

;; XGBoost sorts the queries and labels of a DMatrix once, and does not notice when they
;; change.  A ranking metric keeps the result for the DMatrix, by OS thread, and a ranking
;; objective while it trains on the same one.  "survival:cox" and "cox-nloglik" keep the order
;; of the labels with the DMatrix.  Its next use would score or train the old queries, or end
;; the process: so it is refused, unless what is kept is right for the new ones too.
;;
;; `keep-gradients!` and `keep-scores!` note what XGBoost keeps, right after each round and
;; scoring.  One that failed may have kept something or not, so both are noted: the next use has
;; to be right with each.  No other thread runs then, so they only store: a call of XGBoost could
;; run a callback for the log, which may wait.

(require (only-in ffi/unsafe memcpy)
         (only-in ffi/vector f32vector->cpointer f32vector->list f32vector-length)
         (only-in racket/flonum flsingle)
         (only-in racket/list remove-duplicates split-at)
         (only-in racket/match match match-define struct*)
         (only-in threading ~>)
         (only-in "../foreign.rkt" dmatrix-rows)
         (only-in "../foreign/dmatrix/metadata.rkt"
                  contents
                  dmatrix-contents
                  dmatrix-derived
                  dmatrix-label-length
                  dmatrix-state)
         (only-in "../foreign/error.rkt" status-or-size-ok?)
         (only-in "../foreign/raw/os-thread.rkt" os-thread)
         (only-in "../foreign/structs.rkt"
                  booster-impl-rooms
                  booster-impl-scored
                  booster-impl-trained-on
                  dmatrix-impl-risk-order
                  set-booster-impl-rooms!
                  set-booster-impl-trained-on!
                  set-dmatrix-impl-risk-order!
                  trained-on)
         (only-in "booster.rkt" debiasing-topk ideal-gain ideal-places params-ideal traits)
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

;; ideals: the `traits-ideals` of the metrics of that kind, or that of the objective. With the
;; gain "1" a label counts as the whole number below it.
(define (takes-labels? kind ideals labels)
  (case kind
    [("map" "pre") (andmap binary? labels)]
    [("ndcg") (or (not (member "1" (map ideal-gain ideals))) (andmap degree? labels))]
    [else #t]))

(define (degrees ideals labels)
  (if (member "0" (map ideal-gain ideals)) labels (map truncate labels)))

;; The most places of a query that one of them takes.
(define (most-places ideals)
  (for/fold ([most 0]) ([ideal (in-list ideals)])
    (max most (or (ideal-places ideal) +inf.0))))

;; The labels of the first `places` of each query, in the best order.
(define (best-labels bounds labels places)
  (for/fold ([best '()] [rest labels] #:result best)
            ([start (in-list bounds)] [end (in-list (cdr bounds))])
    (define-values (query others) (split-at rest (- end start)))
    (define top
      (for/list ([label (in-list (sort query >))] [_ (in-range places)])
        label))
    (values (cons top best) others)))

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
(define (ranks-the-same? kind ideals dm then now #:gradients? gradients?)
  (match-define (contents bounds labels weights) (dmatrix-contents dm now))
  (define (same-order? old-labels)
    (define new (f32vector->list labels))
    (define (best numbers)
      (best-labels bounds (degrees ideals numbers) (most-places ideals)))
    (and (takes-labels? kind ideals new)
         (or (not (equal? kind "ndcg"))
             (equal? (best (f32vector->list old-labels)) (best new)))))
  (match (dmatrix-contents dm then)
    [#f #f]
    [(contents old-bounds old-labels old-weights)
     (and (equal? old-bounds bounds)
          (or (not gradients?)
              (same-floats? old-weights weights)
              (same-mean? (f32vector->list old-weights) (f32vector->list weights)))
          (or (same-floats? old-labels labels) (same-order? old-labels)))]))

;; Whether XGBoost surely refused to rank that. It does so before it keeps anything, but may take
;; a label for its remainder by 2^32.
(define (never-ranked? kind ideals dm state)
  (match (dmatrix-contents dm state)
    [(contents bounds labels weights)
     (define numbers (f32vector->list labels))
     (or (not (memv (f32vector-length weights) (list 0 (sub1 (length bounds)))))
         (and (for/and ([label (in-list numbers)]) (< label (expt 2 32)))
              (for/and ([ideal (in-list ideals)]) (not (takes-labels? kind (list ideal) numbers)))))]
    [_ #f]))

;; What `dm` was when a kind of metric ranked it for `b`, and the ideals of its metrics then.
;; certain?: #f if it may not have.
(struct ranked (state ideals certain?) #:authentic)

;; Lists of `ranked` by kind and OS thread, any of which XGBoost may have kept.
(define (scored-states b dm)
  (hash-ref (booster-impl-scored b) dm #hash()))

(define (rankings metrics)
  (remove-duplicates (filter values (map ranking metrics))))

(define (kind-ideals kind ideals)
  (if (equal? kind "ndcg") ideals '(#f)))

;; A metric ranks again if its ideal is another one. A booster only gets more metrics.
(define (ranks-again? then ideals)
  (for/and ([old (in-list (ranked-ideals then))]
            [new (in-list ideals)])
    (not (equal? old new))))

(define (changed-metric b dm kinds all-ideals)
  (define states (scored-states b dm))
  (define now (dmatrix-state dm))
  (define (right? kind then)
    (match-define (ranked state ideals certain?) then)
    (or (eq? state now)
        (ranks-again? then (kind-ideals kind all-ideals))
        (ranks-the-same? kind ideals dm state now #:gradients? #f)
        (and (not certain?) (never-ranked? kind ideals dm state))))
  (for/first ([kind (in-list kinds)]
              #:unless (for/and ([then (in-list (hash-ref states (cons kind (os-thread)) '()))])
                         (right? kind then)))
    kind))

(define (note-rankings! b dm kinds all-ideals #:certain? certain?)
  (define now (dmatrix-state dm))
  (define (add kind old)
    (define ideals (kind-ideals kind all-ideals))
    (define (same? then)
      (and (eq? (ranked-state then) now) (equal? (ranked-ideals then) ideals)))
    (cond
      [certain? (list (ranked now ideals #t))]
      [(ormap same? old) old]
      [else (cons (ranked now ideals #f) old)]))
  (define states
    (for/fold ([states (scored-states b dm)]) ([kind (in-list kinds)])
      (hash-update states (cons kind (os-thread)) (lambda (old) (add kind old)) '())))
  (hash-set! (booster-impl-scored b) dm states))

;; possible: the states of the labels any of which XGBoost may have sorted, with #f for none.
;; checked: the last one that each order is right for. ties?: whether equal labels are in the
;; order of the rows too.
(struct risk-order (possible checked ties?) #:authentic)

(define (risk-order-of dm)
  (or (dmatrix-impl-risk-order dm) (risk-order '(#f) #f #f)))

;; The labels without their signs, or #f.
(define (risk-times dm state)
  (match (dmatrix-contents dm state)
    [(contents _ labels _) (map abs (f32vector->list labels))]
    [_ #f]))

(define (label-count dm state)
  (if (eq? state (dmatrix-state dm))
      (dmatrix-label-length dm)
      (match (dmatrix-contents dm state)
        [(contents _ labels _) (f32vector-length labels)]
        [_ #f])))

;; XGBoost sorts them again if there are more or fewer.
(define (sorts-again? dm sorted now)
  (define old (label-count dm sorted))
  (and old (not (= old (label-count dm now)))))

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
(define (check-risk-order s dm #:ties? ties?)
  (match-define (risk-order possible checked checked-ties?) (risk-order-of dm))
  (define now (dmatrix-state dm))
  (unless (and (eq? checked now) (or checked-ties? (not ties?)))
    (for ([sorted (in-list possible)]
          #:when sorted)
      (unless (or (sorts-again? dm sorted now) (same-order? dm sorted now ties?))
        (refuse s kept-order)))
    (set-dmatrix-impl-risk-order! dm (risk-order possible now ties?))))

;; What the `possible` ones are after a use of `now`.
(define (sorted-after dm now)
  (define (after sorted)
    (if (and sorted (not (sorts-again? dm sorted now))) sorted now))
  (~> (risk-order-of dm) risk-order-possible (map after _) (remove-duplicates eq?)))

(define (note-risk-order! dm sorted #:certain? certain?)
  (match-define (risk-order possible checked ties?) (risk-order-of dm))
  (define all (remove-duplicates (cons (dmatrix-state dm) (append sorted possible)) eq?))
  (set-dmatrix-impl-risk-order! dm (risk-order (if certain? sorted all) checked ties?)))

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
  (match-define (struct* traits ([metrics metrics] [ideals ideals])) t)
  (define kinds (rankings metrics))
  (define metric (and (pair? kinds) (changed-metric b dm kinds ideals)))
  (when metric
    (refuse s (format kept-queries metric)))
  (when (ormap risk? metrics)
    (check-risk-order s dm #:ties? #f)))

;; Whether `dm` was used as it was in the state `before`: a callback for the log may have changed
;; it before the native call.
(define (used? dm before status)
  (and (status-or-size-ok? status) (eq? before (dmatrix-state dm))))

;; score!: scores `dms` with the metrics of `t`, and gives the status to its argument, right
;; after the native call.
(define (keep-scores! b dms t score!)
  (match-define (struct* traits ([metrics metrics] [ideals ideals])) t)
  (define kinds (rankings metrics))
  (define risk-metric? (ormap risk? metrics))
  (define before (map dmatrix-state dms))
  (define sorted
    (for/list ([dm (in-list dms)] [state (in-list before)])
      (and risk-metric? (sorted-after dm state))))
  (define (note! status)
    (for ([dm (in-list dms)] [state (in-list before)] [order (in-list sorted)])
      (define certain? (used? dm state status))
      (note-rankings! b dm kinds ideals #:certain? certain?)
      (when order
        (note-risk-order! dm order #:certain? certain?))))
  (score! (if (or (pair? kinds) risk-metric?) note! void)))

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
  (match-define (struct* traits ([objective objective] [debiasing debiased] [ranking params])) t)
  (define now (dmatrix-state dm))
  ;; With other parameters it ranks again.
  (define (right? last)
    (match-define (trained-on last-dm then old-params certain?) last)
    (define kind (ranking objective))
    (define ideals (list (params-ideal params)))
    (or (not (eq? last-dm dm))
        (eq? then now)
        (not (equal? old-params params))
        (ranks-the-same? kind ideals dm then now #:gradients? #t)
        (and (not certain?) (never-ranked? kind ideals dm then))))
  (unless (andmap right? (booster-impl-trained-on b))
    (refuse s (format kept-gradients objective)))
  (when debiased
    (for ([places (in-list (booster-impl-rooms b))]
          #:when places)
      (unless (places-fit? dm debiased places)
        (refuse s kept-places))))
  (when (risk? objective)
    (check-risk-order s dm #:ties? #t)))

;; What a round of a ranking objective is on: its parameters, and the places that
;; lambdarank_unbiased would make room for, or #f.
(struct ranking-round (params places) #:authentic)

;; What the next round on `dm` will keep: a `ranking-round`, 'order for that of the labels, or #f.
(define (next-training dm t)
  (match-define (struct* traits ([objective objective] [debiasing debiased] [ranking params])) t)
  (cond
    [(ranking objective) (ranking-round params (and debiased (places-of dm debiased)))]
    [(risk? objective) 'order]
    [else #f]))

;; next: the `next-training`. train!: trains round `iter`, and gives the status to its argument,
;; right after the native call.
(define (keep-gradients! b iter dm next train!)
  (define before (dmatrix-state dm))
  (match next
    [#f (train! void)]
    ['order
     (define sorted (sorted-after dm before))
     (train! (lambda (status)
               (note-risk-order! dm sorted #:certain? (used? dm before status))))]
    [_ (train! (lambda (status)
                 (note-round! b iter dm next #:certain? (used? dm before status))))]))

;; XGBoost makes room in round 0 alone, and once.
(define (note-round! b iter dm next #:certain? certain?)
  (match-define (ranking-round params places) next)
  (define kept (booster-impl-trained-on b))
  (define new (trained-on dm (dmatrix-state dm) params certain?))
  (set-booster-impl-trained-on! b (cons new (if certain? '() kept)))
  (define rooms (booster-impl-rooms b))
  (define rooms-after
    (for/list ([room (in-list rooms)])
      (or room (and (zero? iter) places))))
  (set-booster-impl-rooms! b (remove-duplicates (append rooms-after (if certain? '() rooms)))))
