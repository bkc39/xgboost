#lang racket/base

;; The trees of a model, from its JSON. A pruned tree keeps its deleted nodes there, which no
;; other node leads to.

(require (only-in json bytes->jsexpr)
         (only-in racket/format ~a)
         (only-in racket/match match match-define)
         (only-in threading ~>)
         (only-in "booster.rkt" booster-feature-names booster-feature-types)
         (only-in "persist.rkt" booster->model-bytes))

(provide (struct-out leaf)
         (struct-out node)
         (struct-out split)
         (struct-out tree)
         entry-of
         feature-namer
         feature-typer
         model-trees
         tree-nodes
         tree-root)

;; target: the output that the tree adds to, or #f where each leaf has a value for every one.
;; json: its fields.
(struct tree (target json))

(struct node (number cover))
(struct leaf node (values))
;; A number below `threshold` goes to `left`; where `codes` is not #f, these go to `right`.
(struct split node (feature threshold codes left right default-left? gain))

;; What XGBoost writes and Racket's JSON refuses, or reads as 0.0. Quoted text is a match of
;; its own. It stays as it is without a backslash, as every key and value of a tree is; XGBoost
;; does not escape the backslash of a `\u` in a name or attribute, so others are emptied.
(define quoted-or-odd #rx#"\"[^\"\\\\]*(?:\\\\.[^\"\\\\]*)*\"|-?Infinity|NaN|-0E0")
(define odd-numbers
  (hash #"Infinity" #"\"+inf.0\""
        #"-Infinity" #"\"-inf.0\""
        #"NaN" #"\"+nan.0\""
        #"-0E0" #"\"-0.0\""))

(define (readable token)
  (if (regexp-match? #rx#"\\\\" token) #"\"\"" (hash-ref odd-numbers token token)))

(define (->flonum number)
  (if (string? number) (string->number number) (real->double-flonum number)))

(define (model-trees b)
  (match-define (hash* ['learner
                        (hash* ['gradient_booster
                                (hash* ['model (hash* ['trees trees] ['tree_info targets])])])])
    (~> b
        (booster->model-bytes #:format "json")
        (regexp-replace* quoted-or-odd _ readable)
        bytes->jsexpr))
  (for/list ([json (in-list trees)] [target (in-list targets)])
    (tree (and (= (leaf-size json) 1) target) json)))

(define (categories-by-node fields)
  (match-define (hash* ['categories codes]
                       ['categories_nodes nodes]
                       ['categories_segments starts]
                       ['categories_sizes sizes])
    fields)
  (for/hasheqv ([node (in-vector nodes)] [start (in-vector starts)] [size (in-vector sizes)])
    (values node (for/list ([code (in-vector codes start (+ start size))]) code))))

(define (leaf-size json)
  (match-define (hash* ['tree_param (hash* ['size_leaf_vector size])]) json)
  (max 1 (string->number size)))

(define (tree-root t)
  (define fields
    (for/hasheq ([(key value) (in-hash (tree-json t))])
      (values key (if (list? value) (list->vector value) value))))
  (match-define (hash* ['left_children lefts]
                       ['right_children rights]
                       ['split_indices features]
                       ['split_conditions conditions]
                       ['split_type split-types]
                       ['default_left default-lefts]
                       ['loss_changes gains]
                       ['sum_hessian covers])
    fields)
  (define codes (categories-by-node fields))
  (define size (leaf-size (tree-json t)))

  (define (values-of number)
    (cond
      [(tree-target t) (list (->flonum (vector-ref conditions number)))]
      [else
       (define start (* (vector-ref rights number) size))
       (for/list ([value (in-vector (hash-ref fields 'leaf_weights) start (+ start size))])
         (->flonum value))]))

  (let visit ([number 0])
    (define left (vector-ref lefts number))
    (define cover (->flonum (vector-ref covers number)))
    (if (= left -1)
        (leaf number cover (values-of number))
        (split number
               cover
               (vector-ref features number)
               (->flonum (vector-ref conditions number))
               (and (= (vector-ref split-types number) 1) (hash-ref codes number '()))
               (visit left)
               (visit (vector-ref rights number))
               (= (vector-ref default-lefts number) 1)
               (->flonum (vector-ref gains number))))))

;; The root and all nodes below it.
(define (tree-nodes root)
  (let visit ([node root] [others '()])
    (cons node
          (match node
            [(split _ _ _ _ _ left right _ _) (visit left (visit right others))]
            [_ others]))))

;; XGBoost takes names and types of fewer features than the model has.
(define (entry-of entries default)
  (define known (list->vector entries))
  (lambda (feature)
    (if (< feature (vector-length known)) (vector-ref known feature) (default feature))))

;; -> the name of a feature's index.
(define (feature-namer b)
  (entry-of (booster-feature-names b) (lambda (feature) (~a "f" feature))))

(define (feature-typer b)
  (entry-of (booster-feature-types b) (lambda (_feature) "q")))
