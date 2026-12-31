#lang racket/base

;; `plot-tree` draws the nodes of `trees->dataframe`, with the branches of Python's `plot_tree`.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in json bytes->jsexpr jsexpr->bytes)
           (only-in pict pict-height pict-width)
           (only-in polars dataframe polars-null ref series series->list)
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/file file->bytes)
           (only-in racket/format ~a ~s)
           (only-in racket/list first group-by range remove-duplicates second take)
           (only-in racket/match match match-define)
           (only-in racket/string string-join)
           rackunit
           (only-in threading ~>)
           "../main.rkt"
           "../plot.rkt"
           (only-in "../plot/text.rkt" text-width)
           "drawn.rkt"
           (only-in "estimator-data.rkt" X booster-of labels numbers)
           (only-in "fixtures.rkt" call-with-temporary-directory)
           (only-in "python-fixture.rkt" fixture-value read-tree-fixture tree-fixture-names)
           (only-in "refusal.rkt" refused))

  (define directions '("TB" "LR"))

  (define (sorted-texts picture)
    (sort (drawn-texts picture) string<?))

  ;; A tree with one split, whose leaves are 10 and 20.
  (define (one-split name values labels #:categorical [categorical #f] . params)
    (train (dataframe (list (series values #:name name) (series labels #:name "y")))
           #:labels "y"
           #:categorical categorical
           #:rounds 1
           #:max-depth 1
           #:params `((eta . 1) (lambda . 0) (base_score . 0) (min_child_weight . 0) ,@params)
           #:verbosity 0))
  (define steps '(10.0 10.0 20.0 20.0))
  (define size (one-split "size" '(1 2 3 4) steps))
  (define kind (one-split "kind" '("a" "b" "a" "c") '(10.0 20.0 10.0 10.0) #:categorical #t))

  (test-case "the condition of a split says which rows take the branch yes"
    (for* ([(model condition)
            (in-dict (list (cons size "size < 3")
                           (cons (one-split "ratio" '(0.5 1.5 2.5 3.5) steps) "ratio < 2.5")
                           (cons kind "kind in {b}")))]
           [rankdir (in-list directions)])
      (define branches (if (eq? model kind) '("no, missing" "yes") '("yes" "no, missing")))
      (check-equal? (sorted-texts (plot-tree model #:rankdir rankdir))
                    (sort (list* condition "10" "20" branches) string<?))))

  ;; The model with another threshold in its first split, as JSON.
  (define (with-threshold model threshold)
    (~> model
        (booster->model-bytes #:format "json")
        (regexp-replace #rx#"\"split_conditions\":[[][^,]*" _
                        (bytes-append #"\"split_conditions\":[" threshold))
        model-bytes->booster))

  (define (texts-with pattern picture)
    (filter (lambda (text) (regexp-match? pattern text)) (drawn-texts picture)))

  (test-case "the condition on a boolean column is in words"
    (define (condition-of model)
      (match-define (list text) (texts-with #rx"^flag" (plot-tree model)))
      text)
    (define (one-flag values labels . params)
      (apply one-split "flag" values labels params))
    (define halves '(#f #f #t #t))
    (check-equal? (condition-of (one-flag halves steps)) "flag is false")
    (check-equal? (condition-of (one-flag halves steps '(tree_method . "exact"))) "flag is false")
    (define some-missing (list #t #f #t #f polars-null polars-null))
    (define only-missing-differ (one-flag some-missing '(10.0 10.0 10.0 10.0 20.0 20.0)))
    (check-equal? (sorted-texts (plot-tree only-missing-differ))
                  (sort '("flag is true or false" "10" "20" "yes" "no, missing") string<?))
    (check-equal? (predict only-missing-differ
                           (dataframe (list (series some-missing #:name "flag"))))
                  '(10.0 10.0 10.0 10.0 20.0 20.0))
    (for ([(threshold text) (in-dict '((#"0E0" . "flag is neither true nor false")
                                       (#"1E-3" . "flag is false")
                                       (#"1E0" . "flag is false")
                                       (#"1.5" . "flag is true or false")))])
      (check-equal? (condition-of (with-threshold (one-flag halves steps) threshold)) text)))

  (test-case "a threshold is not rounded to another whole number"
    (for ([(sizes expected) (in-dict '(((1 2 123456 123457) . "size < 123456")
                                       ((1.0 2.0 2019.5 2020.0) . "size < 2019.5")
                                       ((1 2 1700000000 1700000512) . "size < 1700000000")))])
      (check-equal? (texts-with #rx"size" (plot-tree (one-split "size" sizes steps)))
                    (list expected))))

  ;; Checks that the texts are at whole pixels, as others are cut, and none is over the next.
  (define (check-texts picture)
    (define from-left (sort (drawn-labels picture) < #:key label-x))
    (for* ([one (in-list from-left)] [place (in-list (list label-x label-y))])
      (check-pred integer? (place one)))
    (for* ([line (in-list (group-by (lambda (one) (round (label-y one))) from-left))]
           [(one next) (in-parallel line (cdr line))])
      (check <= (+ (label-x one) (text-width (label-text one))) (label-x next))))

  (test-case "the first branch is on the left, or on top, as in Python"
    (define (place picture text)
      (for/first ([one (in-list (drawn-labels picture))] #:when (equal? (label-text one) text))
        one))
    (for ([model (in-list (list size kind))] [names (in-list '(("yes" "no, missing")
                                                              ("no, missing" "yes")))])
      (match-define (list one other) names)
      (for ([rankdir (in-list directions)] [across (in-list (list label-x label-y))])
        (define picture (plot-tree model #:rankdir rankdir))
        (check-texts picture)
        (check < (across (place picture one)) (across (place picture other)))
        (check < (across (place picture "10")) (across (place picture "20"))))))

  (test-case "the branch of missing values is the learned one"
    (define model (one-split "size" (list 1 polars-null 3 4) steps))
    (check-not-false (member "yes, missing" (drawn-texts (plot-tree model)))))

  (test-case "the statistics are the gain of a split and the cover of a node"
    (define plain (drawn-texts (plot-tree size)))
    (check-equal? (sort (remove* plain (drawn-texts (plot-tree size #:with-stats? #t))) string<?)
                  '("cover 2" "cover 4" "gain 100")))

  ;; The features, leaves and branches of each tree in the text that Python gives to Graphviz: a
  ;; node, its two branches, and the nodes below each.
  (define (dot-trees model)
    (for/list ([dot (in-list (booster-dump model #:format "dot"))])
      (regexp-match* #rx"label=\"([^\"<:=]*)" dot #:match-select cadr)))

  (define (drawn-tree picture)
    (for/list ([one (in-list (drawn-labels picture))])
      (match (label-text one)
        [(regexp #rx"^(.*) (<|in|is) " (list _ feature _)) feature]
        [(and branch (regexp #rx"^(yes|no)")) branch]
        [_ "leaf"])))

  ;; Checks the boxes and lines of a picture of `nodes` nodes, all inside it.
  (define (check-shape picture nodes)
    (define boxes (drawn-boxes picture))
    (check-equal? (length boxes) nodes)
    (for ([one (in-list (append boxes (drawn-lines picture)))])
      (match-define (list left top width height) one)
      (check >= left 0)
      (check >= top 0)
      (check <= (+ left width) (pict-width picture))
      (check <= (+ top height) (pict-height picture)))
    ;; Sorted by the top, only those that begin above the bottom of a box can be over it.
    (let loop ([boxes (sort boxes < #:key cadr)])
      (match boxes
        [(cons (list left top width height) others)
         (for ([other (in-list others)] #:break (>= (cadr other) (+ top height)))
           (match-define (list other-left _ other-width _) other)
           (check-true (or (<= (+ left width) other-left) (<= (+ other-left other-width) left))
                       (~a "one box over another at " left " " top)))
         (loop others)]
        [_ (void)])))

  ;; How many nodes the tree `i` has. A leaf with several values has several rows.
  (define (node-count table i)
    (define nodes
      (for/list ([tree (in-list (series->list (ref table "Tree")))]
                 [node (in-list (series->list (ref table "Node")))]
                 #:when (= tree i))
        node))
    (length (remove-duplicates nodes)))

  (for ([name (in-list tree-fixture-names)])
    (test-case (~a "the nodes and branches are Python's: " name)
      (define model
        (~> name read-tree-fixture (fixture-value 'model) string->bytes/utf-8 model-bytes->booster))
      (define table (trees->dataframe model))
      (for* ([(nodes i) (in-indexed (dot-trees model))] [rankdir (in-list directions)])
        (define picture (plot-tree model #:tree-idx i #:rankdir rankdir))
        (check-equal? (drawn-tree picture) nodes)
        (check-shape picture (node-count table i)))))

  (define (drawing-rows n)
    (for/list ([i (in-range n)])
      (for/list ([j (in-range 4)]) (sin (* 1.37 (add1 i) (+ j 1.3))))))

  (test-case "a full tree has no box or text over another"
    (define rows (drawing-rows 400))
    (for ([depth (in-range 1 7)])
      (define model
        (train rows
               #:labels (for/list ([i (in-range 400)]) (sin (* i i)))
               #:rounds 1
               #:max-depth depth
               #:params '((min_child_weight . 0) (lambda . 0))
               #:verbosity 0))
      (define nodes (node-count (trees->dataframe model) 0))
      (check > nodes (expt 2 depth))
      (for* ([rankdir (in-list directions)] [stats? (in-list '(#f #t))])
        (define picture (plot-tree model #:rankdir rankdir #:with-stats? stats?))
        (check-shape picture nodes)
        (check-texts picture))))

  ;; A tree in which each of the splits has a leaf and the next split.
  (define (chain depth)
    (define count (add1 (* 2 depth)))
    ;; of-split: the entry of a split, from its number.
    (define (field of-split of-leaf)
      (for/list ([node (in-range count)])
        (if (and (even? node) (< node (sub1 count))) (of-split node) of-leaf)))
    (define (constant entry)
      (field (lambda (_) entry) entry))
    (define tree
      (hasheq 'left_children (field add1 -1)
              'right_children (field (lambda (node) (+ node 2)) -1)
              'parents (for/list ([node (in-range count)])
                         (if (zero? node) 2147483647 (* 2 (quotient (sub1 node) 2))))
              'split_indices (constant 0)
              'split_conditions (field exact->inexact 1.0)
              'split_type (constant 0)
              'default_left (constant 0)
              'loss_changes (constant 1.0)
              'sum_hessian (constant 1.0)
              'base_weights (constant 1.0)
              'tree_param (hasheq 'num_deleted "0" 'num_feature "1" 'num_nodes (~a count)
                                  'size_leaf_vector "1")))
    (define (with-tree json path)
      (match path
        ['() (for/fold ([json json]) ([(key value) (in-hash tree)]) (hash-set json key value))]
        [(cons (? symbol? key) path)
         (hash-update json key (lambda (inner) (with-tree inner path)))]
        [(cons 0 path) (list (with-tree (first json) path))]))
    (~> size
        (booster->model-bytes #:format "json")
        bytes->jsexpr
        (with-tree '(learner gradient_booster model trees 0))
        jsexpr->bytes
        model-bytes->booster))

  (test-case "a deep and narrow tree"
    (define model (chain 60))
    (define picture (plot-tree model))
    (check-equal? (length (remove-duplicates (map second (drawn-boxes picture)))) 61)
    (check-shape picture 121)
    (check-shape (plot-tree model #:rankdir "LR") 121))

  (test-case "a tree that is too large for PNG is refused before it is drawn, but for another file"
    (call-with-temporary-directory
     (lambda (dir)
       (define png (build-path dir "a.png"))
       (define large (chain 5000))
       (define problem "the picture would have more than 32767 pixels in width or height")
       (refused read plot-tree (problem "try #:rankdir \"LR\"") (plot-tree large))
       (refused read plot-tree (problem "try #:rankdir \"TB\"") (plot-tree large #:rankdir "LR"))
       (refused read plot-tree (problem) (plot-tree large #:out-file png))
       (check-false (file-exists? png))
       (define svg (build-path dir "a.svg"))
       (check > (pict-height (plot-tree (chain 900) #:out-file svg)) 32767)
       (check-true (file-exists? svg)))))

  ;; A split of the categories `kinds`, of which the first half has the leaf 20.
  (define (many-kinds kinds)
    (define shares (for*/list ([_ (in-range 4)] [i (in-range (length kinds))]) i))
    (one-split "kind"
               (map (lambda (i) (list-ref kinds i)) shares)
               (map (lambda (i) (if (< i (quotient (length kinds) 2)) 20.0 10.0)) shares)
               #:categorical #t
               '(max_cat_to_onehot . 1)))

  ;; The codes that go to "Yes", which are more than five.
  (define (yes-codes model)
    (first (series->list (ref (trees->dataframe model) "Category"))))

  (test-case "a split shows five of its categories, or codes, and how many there are more"
    (define names (map (lambda (i) (~a "k" (+ 10 i))) (range 24)))
    (define model (many-kinds names))
    (define codes (yes-codes model))
    (define more (- (length codes) 5))
    (check > more 0)
    (define (check-shown shown)
      (define five (string-join (map ~a (take shown 5)) ", "))
      (check-equal? (texts-with #rx" in " (plot-tree model))
                    (list (~a "kind in {" five ", +" more "}"))))
    (define own (dict-ref (booster-categories model) "kind"))
    (check-shown (map (lambda (code) (list-ref own code)) codes))
    (booster-delete-attr! model "xgboost-rkt:categories")
    (check-shown codes))

  (test-case "a leaf shows five of its values"
    (define (leaf-of outputs)
      (define row (range outputs))
      (train '((1) (1))
             #:labels (list row row)
             #:rounds 1
             #:params '((eta . 1) (lambda . 0) (base_score . 0)
                                  (multi_strategy . "multi_output_tree"))
             #:verbosity 0))
    (check-equal? (drawn-texts (plot-tree (leaf-of 2))) '("[0, 1]"))
    (check-equal? (drawn-texts (plot-tree (leaf-of 7))) '("[0, 1, 2, 3, 4, +2]")))

  ;; The condition of the only split on a feature called `feature`.
  (define (condition feature)
    (define model (one-split "size" '(1.0 2.0 3.0 4.0) steps))
    (booster-set-feature-names! model (list feature))
    (match-define (list text) (texts-with #rx" < 3$" (plot-tree model)))
    text)

  (test-case "a long name is shortened, and an unusual one is seen"
    (for ([(name expected) (in-dict '(("größe 高さ" . "größe 高さ < 3")
                                      ("a\nb\u0007c\u2028d" . "\"a\\nb\\ac\\u2028d\" < 3")
                                      ("a\tb" . "\"a\\tb\" < 3")
                                      ("\"a\\tb\"" . "\"\\\"a\\\\tb\\\"\" < 3")
                                      ("a b" . "a b < 3")
                                      ("a, b" . "\"a, b\" < 3")))])
      (check-equal? (condition name) expected))
    (define long (make-string 10000 #\W))
    (check-regexp-match #rx"^W+…W+ < 3$" (condition long))
    (check < (string-length (condition long)) 100))

  (test-case "long names that differ in the middle keep that"
    (define (long middle)
      (~a "the_interaction_of_the_feature_" middle "_and_the_number_of_visits_normalised"))
    (define names (map long '("age" "bmi")))
    (define model
      (train (dmatrix '((0 0) (0 1) (1 0) (1 1)) #:labels '(0 1 10 13) #:feature-names names)
             #:rounds 1
             #:params '((max_depth . 2) (min_child_weight . 0) (lambda . 0))
             #:verbosity 0))
    (for ([pattern (in-list '(#rx"_age_.* < " #rx"_bmi_.* < "))])
      (check-equal? (length (texts-with pattern (plot-tree model))) 1))
    (define kinds (plot-tree (many-kinds (map long (range 10 34)))))
    (define shown (regexp-match* #px"_[0-9]{2}_" (first (texts-with #rx" in " kinds))))
    (check-equal? (length (remove-duplicates shown)) 5))

  (test-case "a category that looks like none, or like several, has quotes"
    (for ([(kind expected)
           (in-dict '(("" . "\"\"") ("a, c" . "\"a, c\"") ("a\n" . "\"a\\n\"")
                                                    ("+7" . "\"+7\"") ("+7a" . "+7a") (7 . "7")))])
      (define others (if (string? kind) '("p" "q") '(8 9)))
      (define odd
        (one-split "kind"
                   (list (first others) kind (first others) (second others))
                   '(10.0 20.0 10.0 10.0)
                   #:categorical '("kind")))
      (check-equal? (texts-with #rx" in " (plot-tree odd)) (list (~a "kind in {" expected "}")))))

  (test-case "leaves and thresholds that are not finite numbers"
    (define broken
      (~> size
          (booster->model-bytes #:format "json")
          (regexp-replace #rx#"\"split_conditions\":[[][^]]*" _
                          #"\"split_conditions\":[-Infinity,NaN,Infinity")
          model-bytes->booster))
    (check-equal? (sorted-texts (plot-tree broken))
                  (sort '("size < -inf.0" "+nan.0" "+inf.0" "yes" "no, missing") string<?)))

  (test-case "the threshold of whole numbers is one"
    (check-equal? (texts-with #rx"size" (plot-tree (with-threshold size #"2.5"))) '("size < 3")))

  (test-case "a tree of one leaf has one box"
    (define picture (plot-tree (one-split "size" '(1 1 1 1) steps)))
    (check-equal? (drawn-texts picture) '("15"))
    (check-shape picture 1))

  (test-case "a fit has the picture of its booster"
    (for ([fit (in-list (list (xgb-regressor-fit X numbers #:n-estimators 2 #:max-depth 2)
                              (xgb-classifier-fit X labels #:n-estimators 2 #:max-depth 2)
                              (xgb-rf-regressor-fit X numbers #:n-estimators 2 #:max-depth 2)))])
      (check-equal? (drawn-labels (plot-tree fit #:tree-idx 1))
                    (drawn-labels (plot-tree (booster-of fit) #:tree-idx 1)))))

  (test-case "a picture is also written to a file"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "a.svg"))
       (check-equal? (drawn-texts (plot-tree size #:out-file file)) (drawn-texts (plot-tree size)))
       (check-regexp-match #rx#"^<[?]xml" (file->bytes file)))))

  (test-case "what is not a tree of the model is refused"
    (define (small . options)
      (train X #:labels numbers #:rounds 3 #:params options #:verbosity 0))
    (define three (small))
    (refused contract plot-tree ("the model has 3 trees, counted from 0")
             (plot-tree three #:tree-idx 3))
    (refused contract plot-tree ("the model has 1 tree,") (plot-tree size #:tree-idx 1))
    (refused contract plot-tree ("given: -1") (plot-tree three #:tree-idx -1))
    (refused contract plot-tree ("\"TB\"" "\"BT\"") (plot-tree three #:rankdir "BT"))
    (refused contract plot-tree ("image-path/c") (plot-tree three #:out-file "a.dot"))
    (refused contract plot-tree ("the model is linear and has no trees")
             (plot-tree (small '(booster . "gblinear"))))
    (refused contract plot-tree ("the model has no trees")
             (plot-tree (train X #:labels numbers #:rounds 0 #:verbosity 0)))
    (refused contract plot-tree ("the model is not trained") (plot-tree (booster)))
    (refused contract plot-tree ("expected a booster, or the result of a fit")
             (plot-tree (trees->dataframe three)))))
