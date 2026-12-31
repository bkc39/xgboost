#lang racket/base

;; With a process_type of "update", XGBoost puts the trees of a model aside, and each round takes
;; the next of them, changes them and puts them back.  It keeps the rest aside until the model is
;; replaced, also while the process_type is "default" again.  It finds those of a round by their
;; places, without a check: so a round must not update once others have had another number of
;; trees, or once a round that failed has lost its own.
;;
;; `round-done!` runs right after the native call, where no other thread runs, so it only stores.

(require (only-in racket/string string-split)
         (only-in "../structs.rkt" booster-impl-update set-booster-impl-update!))

(provide begin-update!
         change-update!
         change-updater!
         changes-trees?
         check-round
         check-resumes
         forget-update!
         round-done!
         update-waits?
         updates?)

;; aside: how many rounds have trees aside.  on?: whether the process_type is "update".
;; updater?: whether the updaters change trees.  fault: 'mixed if the trees aside are no longer
;; for rounds as they are now, 'lost if some may be gone, or #f.
(struct tree-update (aside on? updater? fault) #:authentic)

(define (begin-update! b rounds updater?)
  (set-booster-impl-update! b (tree-update rounds #t updater? #f)))

(define (forget-update! b)
  (set-booster-impl-update! b #f))

;; on?: whether the process_type is "update" from now on.  mixed?: whether the next rounds have
;; other trees than those before.
(define (change-update! b on? updater? #:mixed? mixed?)
  (define update (booster-impl-update b))
  (define fault (or (tree-update-fault update) (and mixed? (trees-aside? update) 'mixed)))
  (set-booster-impl-update! b (tree-update (tree-update-aside update) on? updater? fault)))

(define (change-updater! b updater?)
  (define update (booster-impl-update b))
  (when update
    (change-update! b (tree-update-on? update) updater? #:mixed? #f)))

;; `updaters` is a parameter, or #f for those of the tree_method, which make new trees.  XGBoost
;; takes these for each change of parameters that does not name others.
(define (changes-trees? updaters)
  (and updaters
       (for/and ([updater (in-list (string-split updaters "," #:trim? #f))])
         (and (member updater '("prune" "refresh")) #t))))

(define (trees-aside? update)
  (positive? (tree-update-aside update)))

(define (updates? b)
  (define update (booster-impl-update b))
  (and update (tree-update-on? update)))

;; Whether trees of `b` are aside that a round with the process_type "update" can take.
(define (update-waits? b)
  (define update (booster-impl-update b))
  (and update (trees-aside? update) (not (tree-update-fault update))))

(define (check-resumes who b)
  (define update (booster-impl-update b))
  (when (and update (eq? (tree-update-fault update) 'mixed))
    (raise-arguments-error who
                           (string-append "the rounds after the last update have another number of "
                                          "trees than the ones to update; load the model again")
                           "process_type" "update")))

(define (check-round who b)
  (define update (booster-impl-update b))
  (when (and update (trees-aside? update))
    (when (eq? (tree-update-fault update) 'lost)
      (raise-arguments-error who
                             (string-append "a round that updates trees failed before, and the "
                                            "model may have lost them; load it again")
                             "booster" b))
    (when (and (tree-update-on? update) (not (tree-update-updater? update)))
      (raise-arguments-error who
                             (string-append "an update of trees needs the updater refresh or prune, "
                                            "in each change of the parameters")
                             "booster" b))))

;; ok?: whether the round succeeded.  XGBoost refuses one without trees aside before it takes any.
(define (round-done! b ok?)
  (define update (booster-impl-update b))
  (when (and update (trees-aside? update))
    (define on? (tree-update-on? update))
    (set-booster-impl-update! b
                              (tree-update (if ok?
                                               (sub1 (tree-update-aside update))
                                               (tree-update-aside update))
                                           on?
                                           (tree-update-updater? update)
                                           (if (and on? (not ok?))
                                               'lost
                                               (tree-update-fault update))))))
