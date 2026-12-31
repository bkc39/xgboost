#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-callbacks"]{Callbacks}

@defproc[(training-callback? [v any/c]) boolean?]{
Returns @racket[#t] when @racket[v] is a callback for the @racket[#:callbacks] of
@racket[train] and @racket[cv].
}

@defproc[(training-callback
          [#:before-training before-training (-> model/c any) void]
          [#:before-iteration before-iteration
                              (-> model/c
                                  exact-nonnegative-integer?
                                  (listof (cons/c string? (listof (cons/c string? score/c))))
                                  (or/c boolean? void?))
                              void]
          [#:after-iteration after-iteration
                             (-> model/c
                                 exact-nonnegative-integer?
                                 (listof (cons/c string? (listof (cons/c string? score/c))))
                                 (or/c boolean? void?))
                             void]
          [#:after-training after-training (-> model/c (or/c booster? void?)) void])
         training-callback?]{
Makes a callback of procedures. Those of a round get the model, the round, counted
from 0, and scores: an association list from the name of each evaluation set to one from
the name of each metric to its score. They are the round's own after it, and those of
the round before it in @racket[before-iteration], where round 0 has @racket['()].
Training stops when one returns @racket[#t]; @racket[#f] and void go on.

@racketblock[
(train dtrain
       #:evals `(("valid" . ,dvalid))
       #:callbacks
       (list (training-callback
              #:after-iteration
              (lambda (model round scores)
                (~> scores (dict-ref "valid") (dict-ref "rmse") (< 0.1))))))]

For the scores so far, call @racket[booster-eval-history] on the model. It takes time in
proportion to the rounds.

In @racket[train], @racketidfont{model/c} is a @racket[booster?] and
@racketidfont{score/c} a @racket[flonum?]. In @racket[cv], the model is the list of the
folds' boosters, and a score the pair of the mean and the standard deviation over them;
the sets are @racket["train"] and @racket["test"]:

@racketblock[
(cv dtrain
    #:callbacks
    (list (training-callback
           #:after-iteration
           (lambda (models round scores)
             (define score (~> scores (dict-ref "test") (dict-ref "rmse")))
             (< (car score) 0.1)))))]

All callbacks are called, in the order of the list, even after one of them stops;
printing and @racket[#:early-stopping-rounds] come last. Python has no fixed order,
and skips the others.

After @racket[before-iteration] stops, the round does not run. The scores are empty
without evaluation sets. A booster that @racket[after-training] returns replaces the
model. It keeps its own evaluation history; one without gets that of the training,
except the model of @racket[#:from], which never changes. In @racket[cv] it returns
void. An exception or an escape from a procedure ends the training, and calls no other.
}

@defproc[(early-stopping [#:rounds rounds exact-positive-integer?]
                         [#:data-name data-name (or/c #f string?) #f]
                         [#:metric-name metric-name (or/c #f string?) #f]
                         [#:maximize? maximize? (or/c 'auto boolean?) 'auto]
                         [#:min-delta min-delta (>=/c 0) 0]
                         [#:save-best? save-best? any/c #f])
         training-callback?]{
Stops as @racket[#:early-stopping-rounds] does, by the given evaluation set and
metric, or the last ones. An improvement must be larger than @racket[min-delta]. With
@racket[save-best?], @racket[train] returns the rounds up to the best by that set and
metric only, in a model that keeps no DMatrix alive; a @tt{gblinear} model cannot do
this. If no round runs, it returns the whole model. In @racket[cv] it goes by the mean,
and @racket[save-best?] is an error.

@racketblock[
(train dtrain
       #:rounds 1000
       #:evals `(("train" . ,dtrain) ("valid" . ,dvalid))
       #:eval-metric '("mae" "rmse")
       #:callbacks
       (list (early-stopping #:rounds 20 #:metric-name "mae" #:save-best? #t)))]
}

@defproc[(learning-rate-scheduler
          [rates (or/c (-> exact-nonnegative-integer? (>=/c 0)) (listof (>=/c 0)))])
         training-callback?]{
Sets the learning rate before each round, to the round's entry in a list or what a
procedure returns for the round. A list needs an entry for every round. A rate must be
finite. In @racket[cv] it is set for every fold.

@racketblock[
(define (rate round)
  (* 0.3 (expt 0.99 round)))
(train dtrain #:rounds 100 #:callbacks (list (learning-rate-scheduler rate)))]
}

@defproc[(training-checkpoint [directory path-string?]
                              [#:name name string? "model"]
                              [#:interval interval exact-positive-integer? 100])
         training-callback?]{
Saves the model in @racket[directory], which must exist, after each round whose number,
counted from 0, is a multiple of @racket[interval], but not after round 0. With an
interval of 2, the files of 7 rounds are
@filepath{model_2.ubj}, @filepath{model_4.ubj} and @filepath{model_6.ubj}, with 3, 5
and 7 rounds; with the default interval, 100 rounds write no file, and 101 write the
first. The number in the name counts the earlier rounds of @racket[#:from] too. The
@racket[name] cannot have a directory or a NUL. A file appears when it is complete.
In @racket[cv] it is an error.

@racketblock[
(train dtrain
       #:rounds 1000
       #:max-depth 3
       #:callbacks (list (training-checkpoint "checkpoints")))
(train dtrain #:rounds 99 #:max-depth 3 #:from "checkpoints/model_900.ubj")]
}

The last three callbacks can be used for one training after another, but not for two
at once.
