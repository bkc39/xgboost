#lang racket/base

;; Which quantile DMatrix a model takes: each one that keeps apart what the splits of the
;; model do, however the model was made, and no other.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/vector f32vector f32vector->list u32vector u64vector)
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/list make-list second)
           (only-in racket/match match-define)
           (only-in racket/math nan?)
           rackunit
           (only-in threading ~>)
           (only-in "../core/query-limits.rkt" check-known-bins check-quantile-use)
           (prefix-in foreign: "../foreign.rkt")
           "../foreign/booster/bins.rkt"
           (only-in "../foreign/structs.rkt"
                    quantile-dmatrix-impl-cuts
                    set-quantile-dmatrix-impl-cuts!
                    wrap-booster)
           "../main.rkt"
           "input-kinds.rkt"
           "quantile-data.rkt"
           "refusal.rkt")

  (define split-inside-bin "a split of the model is inside a bin of the quantile DMatrix")
  (define split-by-categories "the model splits a feature by categories")
  (define missing-edge "at an edge that the bins of the evaluation set do not have")

  (define (fit dm
               #:params [params '((max_bin . 16))]
               #:evals [evals '()]
               #:from [from #f]
               #:rounds [rounds 3])
    (train dm #:params (append quiet params) #:rounds rounds #:evals evals #:from from
           #:verbose-eval #f))

  ;; Many values, one value, none, some that are all -4 to 0, a category, and no category.
  ;; Whether the second is missing matters most.
  (define (sound-rows n #:seed seed)
    (for/list ([row (in-list (random-rows n #:seed seed #:missing 1/4))])
      (match-define (list x y _z category) row)
      (list x (if (nan? y) y 3.0) +nan.0 (- category 4.0) category +nan.0)))

  (define sound-types '("q" "q" "q" "q" "c" "c"))

  (define (sound-label row)
    (match-define (list x constant _ negative category _) row)
    (+ (if (nan? x) 2.0 x)
       (if (nan? constant) 5.0 0.0)
       (* 0.3 negative)
       (if (= category 1.0) 1.0 0.0)))

  (define X (sound-rows 300 #:seed 1))
  (define ys (map sound-label X))
  (define weights (for/list ([i (in-range 300)]) (+ 0.25 (modulo i 7))))
  (define labeled `((#:labels . ,ys) (#:feature-types . ,sound-types)))

  ;; The left side has the higher scores. Rows without the second value have those, so all
  ;; that have it go right, at a split at -inf.
  (define one-way "a monotone constraint")

  ;; Names, parameters and the options of a DMatrix.
  (define problems
    `(("gbtree" () ,@labeled)
      ("256 bins" ((max_bin . 256)) ,@labeled)
      ("2 bins" ((max_bin . 2)) ,@labeled)
      ("weights" () (#:weights . ,weights) ,@labeled)
      ("numbers" () (#:labels . ,ys))
      ("each category alone" ((max_cat_to_onehot . 100)) ,@labeled)
      ("dart" ((booster . dart) (rate_drop . 0.5)) ,@labeled)
      ("forests" ((num_parallel_tree . 3) (subsample . 0.7) (seed . 3)) ,@labeled)
      ("pruned" ((updater . "grow_quantile_histmaker,prune") (gamma . 20)) ,@labeled)
      (,one-way ((monotone_constraints . (0 -1 0 0 0 0))) ,@labeled)
      ("leaf by leaf" ((grow_policy . lossguide) (max_leaves . 6)) ,@labeled)
      ("vectors in the leaves" ((multi_strategy . "multi_output_tree"))
                               (#:labels . ,(map list ys weights)))
      ("trees for each label" () (#:labels . ,(map list ys weights)))
      ("several quantiles" ((objective . "reg:quantileerror") (quantile_alpha . (0.2 0.8)))
                           ,@labeled)
      ("ranking" ((objective . "rank:pairwise"))
                 (#:labels . ,(for/list ([y (in-list ys)]) (if (> y 3) 1 0)))
                 (#:group . ,(make-list 10 30)))))

  ;; The matrices hold the same rows. -> names and models.
  (define (made-by-each-route params plain bins again with-ref)
    (define (fit-more dm from)
      (fit dm #:params params #:from from))
    (define from-plain (fit plain #:params params))
    (define from-bins (fit bins #:params params))
    (define continued
      (for/fold ([model from-bins])
                ([dm (in-list (list again plain with-ref plain plain bins))])
        (fit-more dm model)))
    `(("trained on rows" . ,from-plain)
      ("trained on bins" . ,from-bins)
      ("scored on bins" . ,(fit plain #:params params #:evals `(("bins" . ,bins))))
      ("continued" . ,continued)
      ("copied" . ,(~> continued booster->bytes bytes->booster))
      ("loaded" . ,(~> continued booster->model-bytes model-bytes->booster))
      ("loaded from JSON" . ,(~> continued
                                 (booster->model-bytes #:format "json")
                                 model-bytes->booster))
      ("loaded, then continued on bins" . ,(fit-more bins (booster->model-bytes from-plain)))
      ("sliced" . ,(booster-slice continued 2 7))
      ("some rounds of it" . ,(booster-slice continued 1 9 2))))

  (for ([problem (in-list problems)])
    (match-define (list* name own-params options) problem)
    (define params (if (assq 'max_bin own-params) own-params (cons '(max_bin . 16) own-params)))
    (define max-bin (dict-ref params 'max_bin))
    (define (bins #:ref [ref #f])
      (call-with-options quantile-dmatrix
                         (list X)
                         `((#:max-bin . ,max-bin) (#:ref . ,ref) ,@options)))
    (test-case (format "~a: a model takes the bins of the rows it was trained on" name)
      (define plain (call-with-options dmatrix (list X) options))
      (define dtrain (bins))
      (define matrices (list dtrain (bins) (bins #:ref dtrain)))
      (define models
        (made-by-each-route params plain dtrain (bins) (bins #:ref dtrain)))
      (for* ([(route model) (in-dict models)])
        (define expected (predict model plain))
        (define (score dm)
          (booster-eval-one-iter model 0 (list (cons "set" dm))))
        (with-check-info (['route route])
          (for ([dm (in-list matrices)])
            (check-equal? (predict model dm) expected)
            (check-equal? (score dm) (score plain)))))
      (match-define (list* dump same-dump _) (map booster-dump (map cdr models)))
      (check-equal? dump same-dump)
      (when (eq? name one-way)
        (check-true (ormap (lambda (tree) (regexp-match? #rx"f1<-inf" tree)) dump)))))

  (test-case "new leaves, and fewer, for the splits that are there"
    (define plain (dmatrix X #:labels ys))
    (define relabeled (dmatrix X #:labels (reverse ys)))
    (define dm (quantile-dmatrix X #:labels ys #:max-bin 16))
    (define model (fit plain))
    (for ([changes (in-list '(((updater . refresh)) ((updater . prune) (gamma . 20))))])
      (define params `((process_type . update) (max_bin . 16) ,@changes))
      (define updated (fit relabeled #:params params #:from model))
      (check-not-equal? (predict updated plain) (predict model plain))
      (check-equal? (predict updated dm) (predict updated plain))))

  (test-case "models without splits take any bins, but not one of gblinear"
    (define dm (quantile-dmatrix X #:labels ys #:max-bin 16))
    (define plain (dmatrix X #:labels ys))
    (define one-leaf (fit (dmatrix (sound-rows 50 #:seed 9) #:labels (make-list 50 1.0))))
    (check-equal? (predict one-leaf dm) (predict one-leaf plain))
    (check-equal? (predict (fit dm #:rounds 0) dm) (predict (fit plain #:rounds 0) plain))
    (define linear (fit plain #:params '((booster . gblinear) (updater . coord_descent))))
    (define problem "the booster gblinear cannot score a quantile DMatrix; use a dmatrix")
    (refused read predict [problem "DMatrix: "] (predict linear dm))
    (refused read booster-eval-one-iter [problem "evaluation set: \"mine\""]
             (booster-eval-one-iter linear 0 `(("mine" . ,dm)))))

  (define rows (random-rows 200 #:seed 1))
  (define labels (map row->label rows))
  (define rows-other (random-rows 100 #:seed 2))
  (define labels-other (map row->label rows-other))
  (define ones (make-list 100 1.0))
  (define plain (dmatrix rows #:labels labels))
  (define plain-other (dmatrix rows-other #:labels labels-other))
  (define dtrain (quantile-dmatrix rows #:labels labels #:max-bin 16))
  (define other (quantile-dmatrix rows-other #:labels labels-other #:max-bin 16))

  (define (unchecked-scores b dm)
    (define-values (scores _shape) (foreign:booster-predict b dm))
    (f32vector->list scores))

  ;; originals: the rows of `bins`, which get other scores there.
  (define (check-bins-refused b bins originals [problem split-inside-bin])
    (define expected (predict b originals))
    (check-not-equal? (unchecked-scores b bins) expected)
    (refused read predict [problem "feature: "] (predict b bins))
    (refused read booster-eval-one-iter [problem "evaluation set: \"mine\""]
             (booster-eval-one-iter b 0 `(("rows" . ,originals) ("mine" . ,bins))))
    (refused read train [problem] (fit bins #:from b))
    (refused read booster-update-one-iter! [problem] (booster-update-one-iter! b 9 bins))
    (refused read booster-train-one-iter! [problem] (booster-train-one-iter! b 9 bins ones ones))
    (check-equal? (predict b originals) expected))

  (test-case "a model with a split inside a bin is refused, however it was made"
    (define on-bins (fit dtrain))
    (define on-rows (fit plain))
    (for ([(route model)
           (in-dict
            `(("trained on bins" . ,on-bins)
              ("trained on rows" . ,on-rows)
              ("copied" . ,(~> on-bins booster->bytes bytes->booster))
              ("sliced" . ,(booster-slice on-bins 0 2))
              ("trained on its rows after the others" . ,(fit plain-other #:from on-rows))
              ("dart" . ,(fit plain #:params '((max_bin . 16) (booster . dart))))
              ("forests" . ,(fit plain #:params '((max_bin . 16) (num_parallel_tree . 2))))
              ("more bins" . ,(fit plain-other #:params '((max_bin . 64)) #:rounds 1))))])
      (booster-set-param! model "max_bin" 16)
      (with-check-info (['route route])
        (check-bins-refused model other plain-other)))
    (define bytes (booster->model-bytes on-rows))
    (refused read predict [split-inside-bin] (predict (model-bytes->booster bytes) other))
    (refused read train [split-inside-bin] (fit other #:from bytes)))

  (test-case "after bins, a round on other rows brings splits inside of them"
    (define (check-round-on-others round!)
      (define b (~> dtrain fit booster->bytes bytes->booster))
      (check-equal? (predict b dtrain) (predict b plain))
      (round! b)
      (check-not-equal? (unchecked-scores b dtrain) (predict b plain))
      (refused read predict [split-inside-bin] (predict b dtrain)))
    (check-round-on-others (lambda (b) (booster-update-one-iter! b 3 plain-other)))
    (check-round-on-others (lambda (b) (booster-train-one-iter! b 3 plain-other labels-other ones)))
    (refused read predict [split-inside-bin]
             (predict (fit plain-other #:from (fit dtrain)) dtrain)))

  (test-case "only the rounds that score count"
    (define model (fit plain-other #:from (fit dtrain) #:rounds 1))
    (define (score dm range)
      (predict model dm #:iteration-range range))
    (check-equal? (score dtrain '(0 . 3)) (score plain '(0 . 3)))
    (for ([range (in-list '((3 . 4) (2 . 0) (0 . 0)))])
      (refused read predict [split-inside-bin] (score dtrain range))))

  (test-case "a reset does not make the bins of other rows right"
    (define b (fit dtrain))
    (booster-reset! b)
    (check-equal? (predict b dtrain) (predict b plain))
    (refused read predict [split-inside-bin] (predict b other)))

  (test-case "a booster that loads another model takes the bins of that one only"
    (define b (fit dtrain))
    (define loaded (fit other))
    (check-equal? (predict b dtrain) (predict b plain))
    (foreign:booster-load-model-from-bytes! b (booster->model-bytes loaded))
    (check-equal? (predict b other) (predict loaded plain-other))
    (refused read predict [split-inside-bin] (predict b dtrain)))

  ;; A tree of one split takes the first number in the first round, and in the second one the
  ;; other number, at 2.
  (define steps
    (for*/list ([_ (in-range 10)] [a (in-range 2)] [b (in-range 4)])
      (list (exact->inexact a) (exact->inexact b))))
  (define (step-label row)
    (match-define (list a b) row)
    (+ (* 10.0 a) b))
  (define stump '((max_bin . 16) (max_depth . 1) (eta . 1)))
  (define (step-bins data #:ref [ref #f] #:max-bin [max-bin #f])
    (quantile-dmatrix data #:labels (map step-label data) #:ref ref #:max-bin max-bin))
  (define on-steps (step-bins steps #:max-bin 16))
  (define steps-without-2 (filter (lambda (row) (not (= (second row) 2.0))) steps))
  (define without-2 (step-bins steps-without-2 #:max-bin 16))

  (test-case "an evaluation set that a later round could score wrongly is refused before the first"
    (define no-round
      (training-callback #:after-iteration
                         (lambda (_model _round _scores) (fail "a round was done"))))
    (define (squared-error preds dm)
      (values (map - preds (dmatrix-label dm)) (map (lambda (_) 1.0) preds)))
    (define one-round (fit on-steps #:params stump #:rounds 1))
    (for ([options (in-list `(() ((#:early-stopping-rounds . 2))
                                 ((#:objective-fn . ,squared-error))
                                 ((#:from . ,one-round))))])
      (refused read train [missing-edge "#:ref" "evaluation set: \"mine\"" "feature: 1" "edge: 2.0"]
               (call-with-options train
                                  (list on-steps)
                                  `((#:params . ,(append quiet stump))
                                    (#:evals . (("train" . ,on-steps) ("mine" . ,without-2)))
                                    (#:callbacks . (,no-round))
                                    (#:verbose-eval . #f)
                                    ,@options))))
    (define names '("a" "b"))
    (define named (quantile-dmatrix steps #:labels (map step-label steps) #:feature-names names))
    (define named-without-2
      (quantile-dmatrix steps-without-2
                        #:labels (map step-label steps-without-2)
                        #:feature-names names))
    (refused read train [missing-edge "feature: \"b\""]
             (train named #:params quiet #:evals `(("mine" . ,named-without-2)))))

  (test-case "training on a plain matrix may refuse an evaluation set in a later round"
    (define plain-steps (dmatrix steps #:labels (map step-label steps)))
    (define (rounds-with-it n)
      (fit plain-steps #:params stump #:rounds n #:evals `(("mine" . ,without-2))))
    (check-equal? (booster-boosted-rounds (rounds-with-it 1)) 1)
    (refused read train [split-inside-bin] (rounds-with-it 2)))

  (test-case "an evaluation set with every edge between the bins of the training data is taken"
    (define (typed-bins data)
      (quantile-dmatrix data
                        #:labels (map step-label data)
                        #:max-bin 16
                        #:feature-types '("q" "c")))
    (define (map-cells f data)
      (for/list ([row (in-list data)]) (map f row)))
    (define from-1-down (map-cells (lambda (x) (- 1.0 x)) steps))
    (define minus-zeros (map-cells (lambda (x) (if (zero? x) -0.0 x)) from-1-down))
    (define two-categories (filter (lambda (row) (< (second row) 2.0)) steps))
    (define more-levels (append '((0.5 1.5) (7.0 9.0)) steps))
    (define no-rows (csr->quantile-dmatrix (u64vector 0) (u32vector) (f32vector) 2 #:labels '()))
    (define sets
      `(("with #:ref" ,on-steps ,steps-without-2 ,(step-bins steps-without-2 #:ref on-steps))
        ("the same rows" ,on-steps ,steps ,(step-bins steps #:max-bin 16))
        ("more levels" ,on-steps ,more-levels ,(step-bins more-levels #:max-bin 16))
        ("without the last categories"
         ,(typed-bins steps)
         ,two-categories
         ,(typed-bins two-categories))
        ("-0.0 for 0.0"
         ,(step-bins from-1-down #:max-bin 16)
         ,minus-zeros
         ,(step-bins minus-zeros #:max-bin 16))
        ("no rows" ,on-steps () ,no-rows)))
    (define (fit-with training deval)
      (fit training #:params stump #:rounds 8 #:evals `(("mine" . ,deval))))
    (for ([(what set) (in-dict sets)])
      (match-define (list training data deval) set)
      (with-check-info (['set what])
        (define model (fit-with training deval))
        (check-equal? (booster-boosted-rounds model) 8)
        (unless (null? data)
          (define feature-types (dmatrix-feature-types training))
          (define by-value
            (dmatrix data
                     #:labels (map step-label data)
                     #:feature-types (and (pair? feature-types) feature-types)))
          (check-equal? (predict model deval) (predict model by-value))
          (check-equal? (booster-eval-history model)
                        (booster-eval-history (fit-with training by-value)))))))

  ;; Another comparison would put the token of the training data back.
  (test-case "the edges are compared once in a training"
    (define twin (step-bins steps #:max-bin 16))
    (define token (box "new"))
    (define forget
      (training-callback #:after-iteration
                         (lambda (_model round _scores)
                           (when (zero? round)
                             (set-quantile-dmatrix-impl-cuts! twin token))
                           #f)))
    (train on-steps
           #:params (append quiet stump)
           #:rounds 4
           #:evals `(("mine" . ,twin))
           #:callbacks (list forget)
           #:verbose-eval #f)
    (check-eq? (quantile-dmatrix-impl-cuts twin) token))

  (test-case "what a round adds may be inside a bin of a matrix that was right before it"
    (define model (fit on-steps #:params stump #:rounds 1))
    (define (score dm)
      (booster-eval-one-iter model 0 `(("mine" . ,dm))))
    (check-equal? (predict model without-2) (predict model steps-without-2))
    (check-equal? (score without-2)
                  (score (dmatrix steps-without-2 #:labels (map step-label steps-without-2))))
    (booster-update-one-iter! model 1 on-steps)
    (refused read predict [split-inside-bin] (predict model without-2))
    (refused read booster-eval-one-iter [split-inside-bin "evaluation set: \"mine\""]
             (score without-2)))

  (test-case "a round on other bins without a check does not make them right"
    (define b (fit dtrain))
    (foreign:booster-update-one-iter! b 3 other)
    (refused read predict [split-inside-bin] (predict b other)))

  (test-case "a booster without rounds may become one of gblinear"
    (define b (fit dtrain #:rounds 0))
    (check-equal? (predict b dtrain) (predict b plain))
    (booster-set-param! b "booster" "gblinear")
    (refused read predict ["the booster gblinear cannot score a quantile DMatrix"]
             (predict b dtrain)))

  (test-case "an evaluation set with bins of its own is scored if no split is inside of one"
    (define (history training deval)
      (booster-eval-history (fit training #:evals `(("mine" . ,deval)))))
    (define twin (quantile-dmatrix rows #:labels labels #:max-bin 16))
    (define with-ref (quantile-dmatrix rows-other #:labels labels-other #:ref twin))
    (for ([train-on (in-list (list plain dtrain))])
      (check-equal? (history train-on twin) (history plain plain))
      (check-equal? (history train-on with-ref) (history plain plain-other)))
    (refused read train [split-inside-bin "evaluation set: \"mine\"" "feature: " "split: "]
             (history plain other))
    (refused read train [missing-edge "evaluation set: \"mine\"" "feature: " "edge: "]
             (history dtrain other)))

  (test-case "categories that the bins take for numbers are refused"
    (define codes (for/list ([i (in-range 90)]) (list (vector-ref #(0.0 2.0 5.0) (modulo i 3)))))
    (define targets (for/list ([row (in-list codes)]) (if (equal? row '(2.0)) 1.0 0.0)))
    (define (plain-with type)
      (dmatrix codes #:labels targets #:feature-types (list type)))
    (define model (fit (plain-with "c") #:params '((max_bin . 2))))
    (refused read predict [split-by-categories "feature: 0"]
             (predict model (quantile-dmatrix codes #:max-bin 2) #:validate-features? #f))
    (check-equal? (predict model (quantile-dmatrix codes #:max-bin 2 #:feature-types '("c")))
                  (predict model (plain-with "c"))))

  (test-case "the error gives the name of the feature"
    (define names '("a" "b" "c" "d"))
    (define model (fit (dmatrix rows #:labels labels #:feature-names names)))
    (refused read predict [split-inside-bin #rx"feature: \"[a-d]\""]
             (predict model (quantile-dmatrix rows-other #:feature-names names #:max-bin 16))))

  ;; A null handle: a look at its trees fails.
  (test-case "a matrix that is known is not compared again"
    (define b (wrap-booster #f '()))
    (check-exn exn:fail? (lambda () (split-in-bin 'test b dtrain)))
    (trained-on-known-bins! b dtrain)
    (check-false (split-in-bin 'test b dtrain))
    (check-false (split-in-bin 'test b (quantile-dmatrix rows-other #:ref dtrain)))
    (check-not-exn (lambda () (check-known-bins 'test b dtrain)))
    (check-not-exn (lambda () (check-quantile-use 'test b dtrain #:own-bins? #t)))
    (check-exn exn:fail? (lambda () (check-quantile-use 'test b dtrain)))
    (check-exn exn:fail? (lambda () (split-in-bin 'test b other))))

  (test-case "what a call found out is kept until the trees change"
    (define twin (quantile-dmatrix rows #:labels labels #:max-bin 16))
    (define b (~> dtrain fit booster->bytes bytes->booster))
    (check-false (known-bins? b twin))
    (predict b twin)
    (check-true (known-bins? b twin))
    (check-false (known-bins? b dtrain))
    (booster-update-one-iter! b 3 twin)
    (check-true (known-bins? b twin))
    (booster-update-one-iter! b 4 plain)
    (check-false (known-bins? b twin))
    (define scored (quantile-dmatrix rows #:labels labels #:max-bin 16))
    (define model (fit dtrain #:evals `(("twin" . ,scored))))
    (check-true (known-bins? model dtrain))
    (check-true (known-bins? model scored)))

  (test-case "an evaluation set with the same bins is compared once, not in each round"
    (define scored (quantile-dmatrix rows #:labels labels #:max-bin 16))
    (check-false (known-bins? (fit dtrain) scored))
    (fit dtrain #:evals `(("twin" . ,scored)))
    (check-true (known-bins? (fit dtrain) scored))))
