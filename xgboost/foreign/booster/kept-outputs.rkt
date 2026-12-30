#lang racket/base

;; XGBoost lets parameters give a model another number of outputs than its trees have.  Its
;; predictions are then wrong, or end the process, so such a change is refused before it.

(require (only-in json jsexpr->string string->jsexpr)
         (only-in racket/dict in-dict)
         (only-in racket/match match match-define)
         "../error.rkt"
         "../raw/booster.rkt"
         "../structs.rkt"
         (only-in "kept-predictions.rkt" initialized? rounds?)
         (only-in "output-widths.rkt" booster-save-json-config config-outputs))

(provide check-config-outputs
         check-param-outputs
         params->json)

(define output-keys '("objective" "num_class" "num_target" "quantile_alpha" "expectile_alpha"))

(define (params->json params)
  (jsexpr->string (hasheq 'params
                          (for/list ([(key value) (in-dict params)])
                            (list key value)))))

(define (alphas objective)
  (match objective
    [(hash* ['quantile_loss_param (hash* ['quantile_alpha text])])
     `(("quantile_alpha" . ,text))]
    [(hash* ['expectile_loss_param (hash* ['expectile_alpha text])])
     `(("expectile_alpha" . ,text))]
    [_ '()]))

;; What the parameters of a booster say of its outputs.
(define (output-params config)
  (match-define (hash* ['learner (hash* ['objective (and objective (hash* ['name name]))]
                                        ['learner_model_param (hash* ['num_class classes]
                                                                     ['num_target targets])])])
    (string->jsexpr config))
  (list* (cons "objective" name)
         (cons "num_class" classes)
         (cons "num_target" targets)
         (alphas objective)))

;; The number of outputs that an objective must have, or #f.
(define (objective-outputs config)
  (match (hash-ref (string->jsexpr config) 'learner)
    [(hash* ['objective (app alphas (list (cons _ text)))]) (length (string->jsexpr text))]
    [(hash* ['objective (hash* ['name "reg:normal"])]) 2]
    [(hash* ['objective (hash* ['softmax_multiclass_param _])]
            ['learner_train_param (hash* ['num_class classes])])
     (string->number classes)]
    [_ #f]))

(define (check-outputs who outputs new-outputs)
  (unless (= outputs new-outputs)
    (raise-arguments-error who
                           "the parameters give another number of outputs than the model has"
                           "outputs of the model" outputs
                           "outputs of the parameters" new-outputs)))

;; The config of a new booster on which `now` and then `changes` are set.
(define (changed-config who now changes)
  (define b (wrap-booster (xgb-handle who (xgb-booster-create/raw '())) '()))
  (define (set-params! params)
    (xgb-check who (xgb-booster-set-params/raw b (params->json params))))
  (set-params! now)
  (set-params! changes)
  (booster-save-json-config b #:who who))

;; Without rounds a model may get another number of classes, but not of alphas: its first
;; score has one for each.
(define (check-param-outputs who b params)
  (define changes
    (for/list ([(key value) (in-dict params)]
               #:when (member key output-keys))
      (cons key value)))
  (when (and (pair? changes) (initialized? b))
    (define config (booster-save-json-config b #:who who))
    (define now (output-params config))
    (unless (andmap (lambda (change) (member change now)) changes)
      (define changed (changed-config who now changes))
      (define new-outputs (config-outputs changed))
      (define outputs (if (rounds? b) (config-outputs config) new-outputs))
      (check-outputs who outputs (or (objective-outputs changed) new-outputs))
      (check-outputs who outputs new-outputs))))

(define (check-config-outputs who b config)
  (define new-outputs
    (with-handlers ([exn:fail? (lambda (_e) #f)])
      (objective-outputs config)))
  (when (and new-outputs (initialized? b))
    (check-outputs who (config-outputs (booster-save-json-config b #:who who)) new-outputs)))
