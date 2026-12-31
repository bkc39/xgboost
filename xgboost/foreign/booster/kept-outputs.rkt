#lang racket/base

;; XGBoost may raise for a parameter or a configuration after it has changed the model, and it
;; takes some with which the trees no longer give what the objective needs.  So a change of a
;; model is tried on a copy with its first round, and refused if the copy is no longer right.
;; An update of the trees needs a copy with all of them: whether it is refused depends on each,
;; and the native code gives a booster that it refuses its trees back, but not its predictions.

(require (only-in ffi/unsafe/atomic call-as-uninterruptible)
         (only-in json jsexpr->string string->jsexpr)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a)
         (only-in racket/match match match-define match-lambda)
         "../error.rkt"
         "../raw/booster.rkt"
         "../raw/global.rkt"
         "../structs.rkt"
         (only-in "coefficients.rkt" has-coefficients?)
         (only-in "kept-predictions.rkt"
                  boosted-rounds
                  change-params!
                  forget-scored!
                  forget-trained!
                  has-model?
                  rounds?)
         (only-in "output-widths.rkt" booster-save-json-config)
         (only-in "ruinous-params.rkt" needs-margins? ruinous-params)
         (only-in "tree-updates.rkt"
                  begin-update!
                  change-update!
                  change-updater!
                  changes-trees?
                  check-resumes
                  forget-update!
                  update-waits?
                  updates?))

(provide load-config!
         loads-config?
         set-params!)

(define (size? n)
  (or (zero? n) (<= 1e-30 n 1e30)))

(define (fraction? n)
  (and (size? n) (<= n 1)))

(define (count? n)
  (and (exact-integer? n) (< n (expt 2 31))))

(define (level? n)
  (and (count? n) (<= n 3)))

;; Parameters that change neither a tree nor an output, with values that XGBoost surely takes.
;; It would keep one that it refuses, for the next round and for a copy of the model.
(define harmless
  (for*/hash ([(value? keys)
               (in-dict `((,size? "alpha" "eta" "gamma" "lambda" "learning_rate"
                                  "max_delta_step" "min_child_weight" "min_split_loss" "reg_alpha"
                                  "reg_lambda" "scale_pos_weight")
                          (,fraction? "colsample_bylevel" "colsample_bynode" "colsample_bytree"
                                      "subsample")
                          (,count? "max_depth" "max_leaves" "nthread" "n_jobs" "random_state"
                                   "seed")
                          (,level? "verbosity")))]
              [key (in-list keys)])
    (values key value?)))

;; Those that need no other parameter, as "quantile" does.
(define metric
  (pregexp (string-append "^(rmse|rmsle|mae|mape|mphe|logloss|error|merror|mlogloss|auc|aucpr"
                          "|poisson-nloglik|gamma-nloglik|gamma-deviance|cox-nloglik|aft-nloglik"
                          "|normal-nloglik|interval-regression-accuracy|error@0[.]\\d{1,6}"
                          "|tweedie-nloglik@1[.]\\d{1,6}|(ndcg|map|pre)(@[1-9]\\d{0,5})?-?)$")))

(define (harmless? key value)
  (define value? (hash-ref harmless key #f))
  (cond
    [(equal? key "eval_metric") (regexp-match? metric value)]
    [value?
     (and (regexp-match? #px"^\\d+([.]\\d+)?(e-?\\d+)?$" value)
          (value? (string->number value)))]
    [else #f]))

(define (rate? key _value)
  (and (member key '("eta" "learning_rate")) #t))

(define (last-value params name)
  (for/last ([(key value) (in-dict params)]
             #:when (equal? key name))
    value))

(define (all? right? params)
  (for/and ([(key value) (in-dict params)])
    (right? key value)))

(define (params->json params)
  (jsexpr->string (hasheq 'params
                          (for/list ([(key value) (in-dict params)])
                            (list key value)))))

(define (read-learner config)
  (hash-ref (string->jsexpr config) 'learner))

(define (config-of who b)
  (read-learner (booster-save-json-config b #:who who)))

;; The global configuration is of the OS thread, so other Racket threads share it.
(define (global-config)
  (define-values (_status size) (xgb-get-global-config/raw 0 #""))
  (define config (make-bytes size))
  (xgb-get-global-config/raw size config)
  (bytes->string/utf-8 config))

;; What `raw` returns, and the global configuration that it leaves if that is another one.
(define (keep-globals raw)
  (define before (global-config))
  (define after #f)
  (define (run)
    (begin0 (raw)
            (set! after (global-config))))
  (define (keep)
    (dynamic-wind void run (lambda () (xgb-set-global-config/raw before))))
  (define result (call-as-uninterruptible keep))
  (values result (and (not (equal? before after)) after)))

(define (quietly raw)
  (define (raw/quiet)
    (xgb-set-global-config/raw "{\"verbosity\":0}")
    (raw))
  (define-values (result _globals) (keep-globals raw/quiet))
  result)

(define (blank-booster who)
  (wrap-booster (xgb-handle who (xgb-booster-create/raw '())) '()))

;; A model of gblinear, or without rounds, has no slice, but is small.
(define (copy-to-try who b all-rounds?)
  (define (slice)
    (xgb-booster-slice/raw b 0 1 1))
  (define (whole)
    (define snapshot
      (copy-bytes-result who
                         (lambda (capacity buf)
                           (xgb-booster-serialize-to-buffer/raw b capacity buf))))
    (define copy (xgb-handle who (xgb-booster-create/raw '())))
    (define (load)
      (xgb-booster-unserialize-from-buffer/raw copy snapshot))
    (xgb-check who (quietly load))
    copy)
  (wrap-booster (or (and (not all-rounds?) (quietly slice)) (whole)) '()))

;; `raw` takes a booster and whether to be quiet: the copy has given its warnings.
;; update?: whether the process_type is "update" after it, and updater?: whether the updaters
;; then change trees.
(define (change-model! who b raw
                       #:all-rounds? [all-rounds? #f]
                       #:update? [update? #f]
                       #:updater? [updater? #f])
  (define copy (copy-to-try who b all-rounds?))
  (define globals (xgb-check who (keep-globals (lambda () (raw copy #f)))))
  (define model (config-of who b))
  (define changed (config-of who copy))
  (define updates-rest? (and update? (update-waits? b)))
  (define rounds (boosted-rounds b))
  (define starts? (and update? (not (booster-impl-update b)) (> rounds (boosted-rounds copy))))
  (define mixed? (not (equal? (forest model) (forest changed))))
  (when update?
    (check-resumes who b))
  (check-changed who b model changed (or updates-rest? (rounds? b)))
  (when (and updates-rest? mixed?)
    (raise-arguments-error who
                           "the parameters give a round other trees than those to update"
                           "trees to update" (unquoted-printing-string (forest model))
                           "trees of the parameters" (unquoted-printing-string (forest changed))))
  (define ruinous (and (not (ruinous-params model)) (ruinous-params changed)))
  (unless (or (not ruinous) (and (needs-margins? ruinous) (booster-impl-margins? b)))
    (apply raise-arguments-error who ruinous))
  (define same-objective? (equal? (objective-name model) (objective-name changed)))
  (define (change)
    (define status (quietly (lambda () (raw b #t))))
    (when globals
      (xgb-set-global-config/raw globals))
    (when (and (eqv? status xgb-ok) (not same-objective?))
      (forget-trained! b))
    (cond
      [starts? (begin-update! b rounds updater?)]
      [(and (eqv? status xgb-ok) (not (equal? (booster-name model) (booster-name changed))))
       (forget-update! b)]
      [(booster-impl-update b) (change-update! b update? updater? #:mixed? mixed?)]
      [else (void)])
    status)
  (define first-score? (not (equal? (first-score model) (first-score changed))))
  (xgb-check who (change-params! b change #:first-score? first-score?)))

(define tree-count
  (string-append "num_trees is the number of trees that the model has, and it has none; for a "
                 "forest in each round, set num_parallel_tree"))

;; XGBoost takes any number, and then trains no round and saves no model.
(define (check-tree-count who b params)
  (for ([(key value) (in-dict params)]
        #:when (equal? key "num_trees")
        #:unless (or (regexp-match? #px"^\\s*0+\\s*$" value) (rounds? b)))
    (raise-arguments-error who tree-count "num_trees" (unquoted-printing-string value))))

(define (set-params! who b params)
  (check-tree-count who b params)
  (define process (last-value params "process_type"))
  (define updater? (changes-trees? (last-value params "updater")))
  ;; A copy has no trees aside, and would put those that `b` has updated there.
  (define for-copy
    (if (booster-impl-update b)
        (append params (if process '(("process_type" . "default")) '()))
        params))
  (define (raw booster quiet?)
    (xgb-booster-set-params/raw booster
                                (params->json (if quiet?
                                                  (append params '(("verbosity" . "0")))
                                                  for-copy))))
  (cond
    [(or (all? harmless? params) (not (has-model? b)))
     (define other? (not (all? harmless? params)))
     (xgb-check who
                (change-params! b
                                (lambda ()
                                  (begin0 (raw b #f)
                                          (unless (null? params)
                                            (change-updater! b updater?))))
                                #:outputs? (not (all? rate? params))
                                #:kind? other?
                                #:first-score? other?))]
    [else
     (with-handlers ([exn:fail? (lambda (e)
                                  (explain-error who b params)
                                  (raise e))])
       (change-model! who b raw
                      #:all-rounds? process
                      #:update? (if process (equal? process "update") (updates? b))
                      #:updater? updater?))]))

;; XGBoost says of another number of outputs only that `base_score` does not match.
(define (explain-error who b params)
  (define blank (blank-booster who))
  (define (set-all)
    (xgb-booster-set-params/raw blank (params->json params)))
  (when (and (or (rounds? b) (update-waits? b)) (eqv? (quietly set-all) xgb-ok))
    (define model (outputs (config-of who b)))
    (define new (config-of who blank))
    (check-outputs who model (or (objective-outputs new) (named-outputs new model)))))

;; Whether XGBoost takes the configuration of a snapshot, and so makes the metrics again, or
;; skips it, as that of another version. load: loads the snapshot into a booster.
(define (loads-config? who load)
  (define unusual "pre@7654321")
  (define blank (blank-booster who))
  (define (try)
    (xgb-booster-set-params/raw blank (params->json (list (cons "eval_metric" unusual))))
    (load blank))
  (define (metrics)
    (for/list ([metric (in-list (hash-ref (config-of who blank) 'metrics))])
      (hash-ref metric 'name)))
  (and (eqv? (quietly try) xgb-ok) (not (member unusual (metrics)))))

(define (config-version config)
  (hash-ref (string->jsexpr config) 'version))

;; XGBoost skips the configuration of another version, without an error.  Any other one makes
;; the metrics again.
(define (load-config! who b config)
  (define (or-false get)
    (with-handlers ([exn:fail? (lambda (_e) #f)])
      (get config)))
  (define same-version?
    (equal? (or-false config-version) (config-version (booster-save-json-config b #:who who))))
  (define (raw booster [_quiet? #f])
    (define status (xgb-booster-load-json-config/raw booster config))
    (when (and same-version? (eqv? status xgb-ok))
      (forget-scored! booster))
    status)
  (cond
    [(has-model? b)
     (define objective (objective-name (config-of who b)))
     (define new-objective (or-false (lambda (text) (objective-name (read-learner text)))))
     (when (and new-objective (not (equal? new-objective objective)))
       (raise-arguments-error who
                              "the configuration is of another objective than the model"
                              "objective of the model" objective
                              "objective of the configuration" new-objective))
     (define biases (and same-version? (or-false learned-biases)))
     (when biases
       (check-biases who b biases))
     (change-model! who b raw #:update? (and (not same-version?) (updates? b)))
     ;; Without biases, XGBoost makes room again.
     (when (equal? biases '(0 . 0))
       (set-booster-impl-rooms! b '(#f)))]
    [else (xgb-check who (change-params! b (lambda () (raw b))))]))

;; How many places of a query lambdarank_unbiased has a bias for, of the rows with the higher
;; label of a pair and of the others, or #f.
(define (learned-biases config)
  (match (hash-ref (read-learner config) 'objective)
    [(hash* ['lambdarank_param (hash* ['lambdarank_unbiased "1"])]
            ['ti+ (list higher ...)]
            ['tj- (list lower ...)])
     (cons (length higher) (length lower))]
    [_ #f]))

;; XGBoost would go past the end of the rest of what it learns the biases with, which is as long
;; as it was made for the first round.
(define (check-biases who b biases)
  (match-define (cons higher lower) biases)
  (for ([places (in-list (booster-impl-rooms b))]
        #:when (and places (or (> higher (cdr places)) (< lower higher))))
    (raise-arguments-error who
                           (string-append "the configuration does not have the lambdarank_unbiased "
                                          "biases of as many places of a query as the model learns")
                           "places of the model" (cdr places)
                           "places of the configuration" (min higher lower))))

(define (objective-name learner)
  (hash-ref (hash-ref learner 'objective) 'name))

;; What gives the first score of each row: an objective takes the logarithm, say.
(define (first-score learner)
  (match-define (hash* ['learner_model_param (hash* ['base_score score])]) learner)
  (cons (objective-name learner) score))

(define (booster-name learner)
  (hash-ref (hash-ref learner 'gradient_booster) 'name))

;; The trees of a round, or #f if it has none.
(define (forest learner)
  (match-define (hash* ['learner_train_param (hash* ['multi_strategy strategy])]) learner)
  (match-define (cons classes targets) (outputs learner))
  (define n (max classes targets))
  (match (hash-ref learner 'gradient_booster)
    [(hash* ['gbtree_model_param (hash* ['num_parallel_tree trees])])
     (cond
       [(= n 1) (~a trees " for the output")]
       [(equal? strategy "multi_output_tree") (~a trees " for all " n " outputs")]
       [else (~a trees " for each of " n " outputs")])]
    [_ #f]))

;; Outputs are a pair, as three classes are not three labels or alphas.
(define (outputs learner)
  (match-define (hash* ['learner_model_param (hash* ['num_class classes] ['num_target targets])])
    learner)
  (cons (max 1 (string->number classes)) (string->number targets)))

;; Those that parameters have named, and `otherwise` for the rest.
(define (named-outputs learner otherwise)
  (match-define (hash* ['learner_train_param (hash* ['num_class classes] ['num_target targets])])
    learner)
  (define (named text other)
    (define n (string->number text))
    (if (> n 1) n other))
  (cons (named classes (car otherwise)) (named targets (cdr otherwise))))

;; What the objective needs, or #f if that is a number for each label.
(define (objective-outputs learner)
  (match (hash-ref learner 'objective)
    [(hash* ['softmax_multiclass_param (hash* ['num_class n])]) (cons (string->number n) 1)]
    [(or (hash* ['quantile_loss_param (hash* ['quantile_alpha alphas])])
         (hash* ['expectile_loss_param (hash* ['expectile_alpha alphas])]))
     (cons 1 (length (string->jsexpr alphas)))]
    [(hash* ['name "reg:normal"]) '(1 . 2)]
    [_ #f]))

(define (check-changed who b model changed rounds?)
  (define new-outputs (outputs changed))
  (define same-booster? (equal? (booster-name model) (booster-name changed)))
  ;; A linear model has coefficients for its outputs once it has predicted.
  (define linear? (and same-booster? (equal? (booster-name model) "gblinear")))
  (when (or rounds? (and linear? (has-coefficients? b)))
    (check-outputs who (outputs model) new-outputs))
  (when (and rounds? (not same-booster?))
    (raise-arguments-error who
                           "the rounds of the model are of another kind of booster"
                           "booster of the model" (booster-name model)
                           "booster of the parameters" (booster-name changed)))
  (check-outputs who new-outputs (named-outputs changed new-outputs))
  (check-outputs who
                 new-outputs
                 (or (objective-outputs changed)
                     (if (objective-outputs model) '(1 . 1) new-outputs))))

(define (check-outputs who model parameters)
  (define count-of
    (match-lambda
      [(cons 1 targets) targets]
      [(cons classes 1) (unquoted-printing-string (~a classes " classes"))]
      [(cons classes targets)
       (unquoted-printing-string (~a classes " classes of " targets " labels"))]))
  (unless (equal? model parameters)
    (raise-arguments-error who
                           "the parameters give another number of outputs than the model has"
                           "outputs of the model" (count-of model)
                           "outputs of the parameters" (count-of parameters))))
