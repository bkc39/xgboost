#lang racket/base

;; One tree as boxes and lines, with the branches that Graphviz draws for Python's `plot_tree`.

(require (only-in pict
                  blank
                  cc-superimpose
                  dc
                  draw-pict
                  filled-rectangle
                  filled-rounded-rectangle
                  lt-superimpose
                  pict-height
                  pict-width
                  vc-append)
         (only-in racket/dict in-dict)
         (only-in racket/format ~a ~s)
         (only-in racket/list append* append-map last take)
         (only-in racket/match match match-define)
         (only-in racket/math exact-ceiling exact-round)
         (only-in racket/string string-join)
         (only-in "../core/categories.rkt" coding-categories model-coding)
         (only-in "../core/model-contracts.rkt" model->booster)
         (only-in "../core/tree-nodes.rkt"
                  entry-of
                  feature-namer
                  feature-typer
                  leaf
                  model-trees
                  node-cover
                  split
                  split?
                  tree-nodes
                  tree-root)
         (only-in "image.rkt" check-picture-size write-image)
         (only-in "layout.rkt" arrange branch placed placed-children placed-depth)
         (only-in "text.rkt"
                  four-digits
                  line-height
                  one-line
                  plot-text
                  short-names
                  text-width
                  threshold-digits))

(provide plot-tree)

(define split-color "aliceblue")
(define leaf-color "honeydew")
(define line-color "dimgray")

;; Of the categories of a split, or the values of a leaf.
(define shown-at-most 5)

(define (shown entries)
  (take entries (min shown-at-most (length entries))))

(define (listed texts all)
  (define more (- (length all) (length texts)))
  (string-join (if (zero? more) texts (append texts (list (~a "+" more)))) ", "))

;; A name that would be seen as another, as several or as nothing is written as a string.
(define (visible name)
  (define string (~a name))
  (if (and (equal? (one-line string) string)
           (not (regexp-match? #px"^$|^ | $|, |^\"|^[+]\\d+$" string)))
      string
      (~s string)))

;; Which of the two values, 0 and 1, are below the threshold.
(define (flag-condition name threshold)
  (~a name
      (match (list (< 0 threshold) (< 1 threshold))
        ['(#t #t) " is true or false"]
        ['(#t #f) " is false"]
        [_ " is neither true nor false"])))

;; -> a short text for each of `names`.
(define (shortener names lines)
  (define texts
    (for/hash ([name (in-list names)]
               [text (in-list (short-names names (* lines (line-height))))])
      (values name text)))
  (lambda (name) (hash-ref texts name)))

;; -> a procedure from a split to its condition.
(define (condition-writer b splits)
  (define feature-name (feature-namer b))
  (define feature-type (feature-typer b))
  (define categories
    (for/hasheqv ([(feature own) (in-dict (coding-categories (model-coding 'plot-tree b)))])
      (values feature (entry-of own values))))
  (define (name-of node)
    (match-define (split _ _ feature _ _ _ _ _ _) node)
    (visible (feature-name feature)))
  (define (categories-of node)
    (match-define (split _ _ feature _ codes _ _ _ _) node)
    (map (compose1 visible (hash-ref categories feature (lambda () values))) (shown (or codes '()))))
  (define short-name (shortener (map name-of splits) 12))
  (define short-category (shortener (append-map categories-of splits) 6))
  (lambda (node)
    (match-define (split _ _ feature threshold codes _ _ _ _) node)
    (define name (short-name (name-of node)))
    (cond
      [codes (~a name " in {" (listed (map short-category (categories-of node)) codes) "}")]
      [else
       (match (feature-type feature)
         ["i" (flag-condition name threshold)]
         ["int" (~a name " < " (threshold-digits (ceiling threshold)))]
         [_ (~a name " < " (threshold-digits threshold))])])))

(define (leaf-text outputs)
  (match outputs
    [(list output) (four-digits output)]
    [_ (~a "[" (listed (map four-digits (shown outputs)) outputs) "]")]))

;; At half a pixel a text loses its lowest row. Of even sizes, the half is a whole number.
(define (even x)
  (* 2 (exact-ceiling (/ x 2))))

(define (words string)
  (define drawn (plot-text string))
  (lt-superimpose drawn (blank (even (pict-width drawn)) (even (pict-height drawn)))))

;; line: the height of a line.
(define (box texts color line)
  (define inside (apply vc-append (map words texts)))
  (cc-superimpose (filled-rounded-rectangle (even (+ (pict-width inside) line))
                                            (even (+ (pict-height inside) (* 1/2 line)))
                                            (* 1/4 line)
                                            #:color color
                                            #:border-color line-color)
                  inside))

(define (branch-text yes? missing?)
  (~a (if yes? "yes" "no") (if missing? ", missing" "")))

;; label: that of the branch to the box, or #f for the root.
(struct vertex (box label))

;; across: the size of a pict across the ranks.
(define (tree->branch b root with-stats? across)
  (define line (line-height))
  (define condition (condition-writer b (filter split? (tree-nodes root))))
  (define (stats node)
    (define cover (~a "cover " (four-digits (node-cover node))))
    (match node
      [_ #:when (not with-stats?) '()]
      [(split _ _ _ _ _ _ _ _ gain) (list (~a "gain " (four-digits gain)) cover)]
      [_ (list cover)]))
  (define (visit node label)
    (define-values (text color children)
      (match node
        [(leaf _ _ outputs) (values (leaf-text outputs) leaf-color '())]
        [(split _ _ _ _ codes left right default-left? _)
         (values (condition node)
                 split-color
                 (list (visit left (branch-text (not codes) default-left?))
                       (visit right (branch-text codes (not default-left?)))))]))
    (define node-box (box (cons text (stats node)) color line))
    (define label-pict (and label (words label)))
    (branch (vertex node-box label-pict)
            (max (across node-box) (if label-pict (across label-pict) 0))
            children))
  (visit root #f))

(define (all-placed root)
  (let visit ([one root] [others '()])
    (cons one (foldr visit others (placed-children one)))))

;; -> where each rank starts, and where the last one ends.
(define (rank-starts nodes along gap)
  (define sizes (make-hasheqv))
  (for ([one (in-list nodes)])
    (match-define (placed (vertex box _) _ _ depth _) one)
    (hash-update! sizes depth (lambda (size) (max size (along box))) 0))
  (for/fold ([starts '(0)] #:result (reverse starts))
            ([depth (in-range (hash-count sizes))])
    (cons (+ (car starts) (hash-ref sizes depth) gap) starts)))

(struct item (pict x y))

;; -> the items of a picture, back to front, with its width and height.
;; down?: whether the ranks go down, and not to the right; across, along: the size of a pict in
;; these directions.
(define (lay-out root down? across along)
  (define half (exact-round (* 1/2 (line-height))))
  (define quarter (exact-ceiling (* 1/4 (line-height))))
  (define label-room (if down? (even (line-height)) (+ quarter (text-width (branch-text #t #t)) quarter)))
  (define gap (exact-ceiling (+ half label-room half)))
  (define nodes (all-placed (arrange root (if down? half quarter))))
  (define starts (list->vector (rank-starts nodes along gap)))
  (define-values (least most)
    (for/fold ([least 0] [most 0]) ([one (in-list nodes)])
      (match-define (placed _ size center _ _) one)
      (values (min least (- center (/ size 2))) (max most (+ center (/ size 2))))))

  ;; pict: in the middle at `center`, and from `start` on.
  (define (put pict center start)
    (define across-start (floor (- (+ half (- center least)) (/ (across pict) 2))))
    (define along-start (+ half start))
    (if down? (item pict across-start along-start) (item pict along-start across-start)))
  (define (line breadth length)
    (filled-rectangle (if down? breadth length) (if down? length breadth)
                      #:color line-color
                      #:draw-border? #f))
  (define (line-along center start end)
    (put (line 1 (- end start)) center start))

  (define (items-of one)
    (match-define (placed (vertex box _) _ center depth children) one)
    (define start (vector-ref starts depth))
    (define next (vector-ref starts (add1 depth)))
    (define fork (+ (- next gap) half))
    (define branches
      (for/list ([child (in-list children)])
        (match-define (placed (vertex _ label) _ child-center _ _) child)
        (define label-start (- next (along label) (if down? 0 quarter)))
        (list (line-along child-center fork (if down? label-start (- label-start quarter)))
              (put label child-center label-start))))
    (cons (put box center start)
          (match children
            ['() '()]
            [(list (placed _ _ first _ _) (placed _ _ second _ _))
             (list* (line-along center (+ start (along box)) fork)
                    (put (line (add1 (- second first)) 1) (/ (+ first second) 2) fork)
                    (append* branches))])))

  (define across-size (exact-ceiling (+ (- most least) (* 2 half))))
  (define end (- (vector-ref starts (sub1 (vector-length starts))) gap))
  (define along-size (exact-ceiling (+ end (* 2 half))))
  (values (lambda () (append-map items-of nodes))
          (if down? across-size along-size)
          (if down? along-size across-size)))

(define (draw-items items width height)
  (define (draw target x y)
    (for ([one (in-list items)])
      (draw-pict (item-pict one) target (+ x (item-x one)) (+ y (item-y one)))))
  (cc-superimpose (filled-rectangle width height #:color "white" #:draw-border? #f)
                  (dc draw width height)))

(define (plot-tree model
                   #:tree-idx [tree-idx 0]
                   #:with-stats? [with-stats? #f]
                   #:rankdir [rankdir "TB"]
                   #:out-file [out-file #f])
  (define b (model->booster model))
  (define down? (equal? rankdir "TB"))
  (define-values (across along)
    (if down? (values pict-width pict-height) (values pict-height pict-width)))
  (define root (tree-root (list-ref (model-trees b) tree-idx)))
  (define-values (items width height)
    (lay-out (tree->branch b root with-stats? across) down? across along))
  (check-picture-size 'plot-tree width height out-file
                      (~a "#:rankdir "
                          (if down? "\"LR\"" "\"TB\"")
                          ", an #:out-file of another format than PNG, or trees->dataframe")
                      "tree" tree-idx)
  (define picture (draw-items (items) width height))
  (when out-file
    (write-image 'plot-tree picture out-file))
  picture)
