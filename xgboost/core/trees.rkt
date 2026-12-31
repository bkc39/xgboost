#lang racket/base

;; The trees of a model as a table: the rows of Python's `trees_to_dataframe`.

(require (only-in polars dataframe polars-null series)
         (only-in racket/list append*)
         (only-in racket/match match match-define)
         (only-in "model-contracts.rkt" model->booster)
         (only-in "tree-nodes.rkt"
                  feature-namer
                  feature-typer
                  leaf
                  leaf?
                  model-trees
                  node-number
                  split
                  tree-nodes
                  tree-root
                  tree-target))

(provide trees->dataframe)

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

;; feature-name, feature-type: of a feature's index.
(define (tree-rows i t feature-name feature-type)
  (define target (tree-target t))

  (define (leaf-rows node)
    (match-define (leaf number cover values) node)
    (for/list ([value (in-list values)] [output (in-naturals (or target 0))])
      (row i output number "Leaf"
           polars-null polars-null polars-null polars-null
           value cover polars-null)))

  (define (split-row node)
    (match-define (split number cover feature threshold codes
                         (app node-number left) (app node-number right) default-left? gain)
      node)
    (define-values (default other) (if default-left? (values left right) (values right left)))
    (define-values (condition yes no)
      (match (feature-type feature)
        [_ #:when codes (values polars-null right left)]
        ["i" (values polars-null other default)]
        ;; Of a threshold above -1, Python has 0.0 and not -0.0.
        ["int" (values (+ 0.0 (ceiling threshold)) left right)]
        [_ (values threshold left right)]))
    (row i (or target polars-null) number (feature-name feature)
         condition (node-id i yes) (node-id i no) (node-id i default)
         gain cover (or codes polars-null)))

  (append* (for/list ([node (in-list (sort (tree-nodes (tree-root t)) < #:key node-number))])
             (if (leaf? node) (leaf-rows node) (list (split-row node))))))

(define (trees->dataframe model)
  (define b (model->booster model))
  (define feature-name (feature-namer b))
  (define feature-type (feature-typer b))
  (define rows
    (append* (for/list ([t (in-list (model-trees b))] [i (in-naturals)])
               (tree-rows i t feature-name feature-type))))
  (dataframe (for/list ([column (in-list columns)])
               (match-define (list name type cell) column)
               (series (map cell rows) #:name name #:dtype type))))
