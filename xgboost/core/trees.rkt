#lang racket/base

;; The trees of a model as a table: the rows of Python's `trees_to_dataframe`, from the JSON
;; of the model. A pruned tree keeps its deleted nodes there, which no other node leads to.

(require (only-in json bytes->jsexpr)
         (only-in polars dataframe polars-null series)
         (only-in racket/format ~a)
         (only-in racket/list append*)
         (only-in racket/match match match-define)
         (only-in threading ~>)
         (only-in "booster.rkt" booster-feature-names booster-feature-types)
         (only-in "model-contracts.rkt" model->booster)
         (only-in "persist.rkt" booster->model-bytes))

(provide trees->dataframe)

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

;; -> the trees, and the output that each adds to.
(define (model-trees b)
  (match-define (hash* ['learner
                        (hash* ['gradient_booster
                                (hash* ['model (hash* ['trees trees] ['tree_info targets])])])])
    (~> b
        (booster->model-bytes #:format "json")
        (regexp-replace* quoted-or-odd _ readable)
        bytes->jsexpr))
  (values trees targets))

(struct row (tree target node feature split yes no missing gain cover category))

(define (node-id tree node)
  (string-append (number->string tree) "-" (number->string node)))

(define columns
  `(("Tree" int64 ,row-tree)
    ("Target" int64 ,row-target)
    ("Node" int64 ,row-node)
    ("ID" string ,(lambda (r) (node-id (row-tree r) (row-node r))))
    ("Feature" string ,row-feature)
    ("Split" float64 ,row-split)
    ("Yes" string ,row-yes)
    ("No" string ,row-no)
    ("Missing" string ,row-missing)
    ("Gain" float64 ,row-gain)
    ("Cover" float64 ,row-cover)
    ("Category" (list int64) ,row-category)))

;; The nodes that the root leads to, by number.
(define (reachable-nodes lefts rights)
  (define nodes
    (let visit ([node 0] [others '()])
      (define left (vector-ref lefts node))
      (cons node
            (if (= left -1)
                others
                (visit left (visit (vector-ref rights node) others))))))
  (sort nodes <))

(define (categories-by-node fields)
  (match-define (hash* ['categories codes]
                       ['categories_nodes nodes]
                       ['categories_segments starts]
                       ['categories_sizes sizes])
    fields)
  (for/hasheqv ([node (in-vector nodes)] [start (in-vector starts)] [size (in-vector sizes)])
    (values node (for/list ([code (in-vector codes start (+ start size))]) code))))

;; feature-name, feature-type: of a feature's index.
(define (tree-rows tree target tree-json feature-name feature-type)
  (define fields
    (for/hasheq ([(key value) (in-hash tree-json)])
      (values key (if (list? value) (list->vector value) value))))
  (match-define (hash* ['left_children lefts]
                       ['right_children rights]
                       ['split_indices features]
                       ['split_conditions conditions]
                       ['split_type split-types]
                       ['default_left default-lefts]
                       ['loss_changes gains]
                       ['sum_hessian covers]
                       ['tree_param (hash* ['size_leaf_vector (app string->number leaf-size)])])
    fields)
  (define leaf-vectors? (> leaf-size 1))
  (define codes (categories-by-node fields))

  (define (leaf-row node output value)
    (row tree output node "Leaf"
         polars-null polars-null polars-null polars-null
         (->flonum value)
         (->flonum (vector-ref covers node))
         polars-null))

  (define (leaf-rows node)
    (define index (vector-ref rights node))
    (if leaf-vectors?
        (for/list ([output (in-range leaf-size)]
                   [value (in-vector (hash-ref fields 'leaf_weights) (* index leaf-size))])
          (leaf-row node output value))
        (list (leaf-row node target (vector-ref conditions node)))))

  (define (split-row node)
    (define left (vector-ref lefts node))
    (define right (vector-ref rights node))
    (define-values (default other)
      (if (= (vector-ref default-lefts node) 1) (values left right) (values right left)))
    (define feature (vector-ref features node))
    (define threshold (->flonum (vector-ref conditions node)))
    (define-values (split yes no category)
      (match (feature-type feature)
        [_ #:when (= (vector-ref split-types node) 1)
           (values polars-null right left (hash-ref codes node polars-null))]
        ["i" (values polars-null other default polars-null)]
        ;; Of a threshold above -1, Python has 0.0 and not -0.0.
        ["int" (values (+ 0.0 (ceiling threshold)) left right polars-null)]
        [_ (values threshold left right polars-null)]))
    (row tree
         (if leaf-vectors? polars-null target)
         node
         (feature-name feature)
         split
         (node-id tree yes)
         (node-id tree no)
         (node-id tree default)
         (->flonum (vector-ref gains node))
         (->flonum (vector-ref covers node))
         category))

  (append* (for/list ([node (in-list (reachable-nodes lefts rights))])
             (if (= (vector-ref lefts node) -1) (leaf-rows node) (list (split-row node))))))

;; XGBoost takes names and types of fewer features than the model has.
(define (entry-of entries default)
  (define known (list->vector entries))
  (lambda (feature)
    (if (< feature (vector-length known)) (vector-ref known feature) (default feature))))

(define (trees->dataframe model)
  (define b (model->booster model))
  (define feature-name (entry-of (booster-feature-names b) (lambda (feature) (~a "f" feature))))
  (define feature-type (entry-of (booster-feature-types b) (lambda (_feature) "q")))
  (define-values (trees targets) (model-trees b))
  (define rows
    (append* (for/list ([tree (in-list trees)] [target (in-list targets)] [i (in-naturals)])
               (tree-rows i target tree feature-name feature-type))))
  (dataframe (for/list ([column (in-list columns)])
               (match-define (list name type cell) column)
               (series (map cell rows) #:name name #:dtype type))))
