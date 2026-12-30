#lang racket/base

;; Input that XGBoost does not check, or for which its own error ends the process, says
;; nothing or is of an earlier call.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           ffi/vector
           (only-in racket/dict in-dict)
           (only-in racket/file display-to-file)
           (only-in racket/match match-define)
           (only-in racket/system process* system*)
           rackunit
           (prefix-in foreign: "../foreign.rkt")
           "../main.rkt"
           "fixtures.rkt"
           "refusal.rkt")

  (define rows '((1.0 2.0) (3.0 4.0) (5.0 6.0) (7.0 8.0)))
  (define grades '(0 1 0 1))
  (define quiet '((verbosity . 0)))
  (define softprob '((num_class . 6) (objective . "multi:softprob")))
  (define dm (dmatrix rows #:labels grades))
  (define model (train dm #:rounds 3 #:params quiet))

  (define no-labels "the objective needs labels, and the data has none")

  ;; With a first score, XGBoost trains multi:softprob without labels to empty trees.
  (test-case "an objective needs labels"
    (define unlabeled (dmatrix rows))
    (define classes '((num_class . 3) (base_score . "[0.5, 0.5, 0.5]")))
    (for ([(objective params) (in-hash (hash "multi:softprob" classes
                                             "multi:softmax" classes
                                             "reg:squarederror" '((base_score . 0.5))
                                             "binary:logistic" '()
                                             "rank:ndcg" '((base_score . 0.5))
                                             "survival:aft" '()))])
      (define all-params (append params quiet))
      (refused read train (no-labels (format "objective: ~s" objective))
               (train unlabeled #:objective objective #:params all-params))
      (refused read cv (no-labels)
               (cv unlabeled #:objective objective #:params all-params #:folds 2))
      (define b (booster))
      (for ([(key value) (in-dict (append all-params `((objective . ,objective))))])
        (booster-set-param! b key value))
      (refused read booster-update-one-iter! (no-labels) (booster-update-one-iter! b 0 unlabeled))))

  (test-case "bounds are the labels of a survival objective"
    (define bounded (dmatrix rows #:label-lower-bound '(1 2 3 4) #:label-upper-bound '(5 6 7 8)))
    (check-equal? (booster-boosted-rounds
                   (train bounded #:rounds 2 #:objective "survival:aft" #:params quiet))
                  2))

  (test-case "an evaluation set of a ranking metric without labels is an error of train"
    (for* ([metric (in-list '("ndcg" "map" "pre"))]
           [unlabeled (in-list (list (dmatrix rows) (dmatrix rows #:group '(2 2))))])
      (define evals (list (cons "valid" unlabeled)))
      (check-exn #rx"^train: .*[Ll]abel"
                 (lambda () (train dm #:rounds 1 #:eval-metric metric #:params quiet #:evals evals)))))

  (define ((constant-gradients n) _margins _dm)
    (values (make-f32vector n 0.5) (make-f32vector n 1.0)))

  (test-case "given gradients need no labels"
    (for ([(objective params) (in-hash (hash "rank:ndcg" '()
                                             "multi:softprob" '((num_class . 1))
                                             "reg:absoluteerror" '()
                                             "reg:quantileerror" '((quantile_alpha . 0.5))))])
      (define b
        (train (dmatrix rows) #:rounds 2 #:objective objective #:params (append params quiet)
               #:objective-fn (constant-gradients 4)))
      (check-equal? (booster-boosted-rounds b) 2 objective)
      (check-equal? (length (predict b rows)) 4 objective)))

  (test-case "gradients have one value for each row and output, from the first round on"
    (define problem "the gradient does not have one value for each row and output")
    (define classes (cons '(num_class . 3) quiet))
    (define (train-on n params)
      (train dm #:rounds 1 #:params params #:objective-fn (constant-gradients n)))
    (for ([n (in-list '(0 3 5 8))])
      (define given (format "given: ~a" n))
      (refused read train (problem "expected: 4" given) (train-on n quiet))
      (for ([b (in-list (list (booster)
                              (train dm #:rounds 0 #:params quiet)
                              model
                              (model-bytes->booster (booster->model-bytes model))))])
        (refused read booster-train-one-iter! (problem "expected: 4" given)
                 (booster-train-one-iter! b 0 dm (make-f32vector n 0.5) (make-f32vector n 1.0)))
        (check-true (<= (booster-boosted-rounds b) 3))))
    (refused read train (problem "expected: 12" "given: 4" "rows: 4" "outputs: 3")
             (train-on 4 (cons '(objective . "multi:softprob") classes)))
    (refused read cv (problem "expected: 2" "given: 4")
             (cv dm #:rounds 1 #:folds 2 #:params quiet #:objective-fn (constant-gradients 4)))
    (refused read train ("different lengths" "gradient: 4" "Hessian: 5")
             (train dm #:rounds 1 #:params quiet
                    #:objective-fn (lambda (_margins _dm)
                                     (values (make-f32vector 4 0.5) (make-f32vector 5 1.0))))))

  ;; The first score of such a booster is 0.5, whatever the mean of the labels is.
  (define counts (dmatrix rows #:labels '(0 1 2 5)))

  (define (step! b n)
    (booster-train-one-iter! b 0 counts (make-f32vector n 0.5) (make-f32vector n 1.0)))

  (define (new-booster params)
    (define b (booster))
    (for ([(key value) (in-dict params)])
      (booster-set-param! b key value))
    b)

  (test-case "a new booster trains with given gradients"
    (define b (booster))
    (define with-first-score (new-booster '((base_score . 0.5))))
    (step! b 4)
    (step! with-first-score 4)
    (check-equal? (predict b counts) (predict with-first-score counts)))

  (test-case "a round that is refused leaves a new booster as it was"
    (for ([(params refused-lengths) (in-hash (hash quiet '(0 3 8)
                                                   (append softprob quiet) '(4 13)))])
      (define b (new-booster params))
      (define unused (new-booster params))
      (for ([n (in-list refused-lengths)])
        (check-exn #rx"one value for each row and output" (lambda () (step! b n)))
        (check-equal? (booster-num-feature b) 0)
        (check-equal? (booster-config b) (booster-config unused)))
      (booster-update-one-iter! b 0 counts)
      (booster-update-one-iter! unused 0 counts)
      (check-equal? (predict b counts) (predict unused counts))))

  (test-case "given gradients need rows"
    (define none (csr->dmatrix (u64vector 0) (u32vector) (f32vector) 2))
    (define (no-gradients _margins _dm)
      (values '() '()))
    (define problem "a round with given gradients needs rows")
    (refused read train (problem "#<dmatrix:0x2>")
             (train none #:rounds 1 #:params quiet #:objective-fn no-gradients))
    (for ([b (in-list (list (booster) (train dm #:rounds 0 #:params quiet) model))])
      (refused read booster-train-one-iter! (problem)
               (booster-train-one-iter! b 0 none '() '())))
    (check-equal? (booster-boosted-rounds (train none #:rounds 2 #:params quiet)) 2))

  (define narrow (dmatrix '((1.0) (3.0)) #:labels '(0 1)))
  (define not-the-width "does not have the model's number of features")

  (test-case "an evaluation set has as many features as the model"
    (define evals (list (cons "train" dm) (cons "valid" narrow)))
    (define patterns
      (list not-the-width "features: 2" "columns: 1" "evaluation set: \"valid\""))
    (check-refused 'read 'train patterns
                   (lambda () (train dm #:rounds 1 #:evals evals #:params quiet)))
    (check-refused 'read 'train patterns
                   (lambda () (train dm #:rounds 1 #:evals evals #:params quiet #:from model)))
    (check-refused 'read 'booster-eval-one-iter patterns
                   (lambda () (booster-eval-one-iter model 0 evals))))

  (test-case "an evaluation set from a file may have fewer features"
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "valid.txt"))
       (put! "0 0:1\n1 0:3\n" file)
       (define valid (uri->dmatrix file #:format "libsvm"))
       (check-equal? (dmatrix-cols valid) 1)
       (for ([read-in (in-list (list valid (dmatrix-slice valid '(1 0))))])
         (define evals (list (cons "valid" read-in)))
         (define b (train dm #:rounds 1 #:evals evals #:params quiet #:verbose-eval #f))
         (check-regexp-match #rx"valid-rmse" (booster-eval-one-iter b 0 evals))))))

  (define (bounds bounded field)
    (f32vector->list (foreign:dmatrix-get-float-info bounded field)))

  (test-case "bounds that are not one for each row are not sliced"
    (for ([field (in-list '("label_lower_bound" "label_upper_bound"))]
          [n (in-list '(2 5))])
      (define bounded (dmatrix rows))
      (foreign:dmatrix-set-float-info! bounded field (make-f32vector n 1.0))
      (refused read dmatrix-slice
               ("there is not one bound for each row"
                (format "field: ~s" field) (format "bounds: ~a" n) "rows: 4")
               (dmatrix-slice bounded '(0 3)))
      (refused read cv ("there is not one bound for each row") (cv bounded #:folds 2)))
    (define bounded (dmatrix rows #:label-lower-bound '(1 2 3 4) #:label-upper-bound '(5 6 7 8)))
    (define slice (dmatrix-slice bounded '(3 0)))
    (check-equal? (bounds slice "label_lower_bound") '(4.0 1.0))
    (check-equal? (bounds slice "label_upper_bound") '(8.0 5.0)))

  (test-case "a slice is of rounds that the model has"
    (define (check-slice begin-layer end-layer pattern)
      (check-refused 'contract 'booster-slice (list pattern #rx"blaming: [^\n]*bad-input-test")
                     (lambda () (booster-slice model begin-layer end-layer)))
      (check-refused 'contract 'booster-slice (list pattern)
                     (lambda () (foreign:booster-slice model begin-layer end-layer))))
    (check-slice 0 4 "end-layer is 4, but the model has 3 rounds")
    (check-slice 3 0 "begin-layer is 3, but the model has 3 rounds")
    (check-slice -1 2 "begin-layer is -1")
    (check-slice 2 1 "from begin-layer 2 to end-layer 1 has no rounds")
    (check-slice 0 -1 "has no rounds")
    (for ([slice (in-list '((0 3 1 3) (0 0 1 3) (1 0 1 2) (1 3 2 1) (0 3 2 2) (0 0 4 1)))])
      (match-define (list begin-layer end-layer step rounds) slice)
      (check-equal? (booster-boosted-rounds (booster-slice model begin-layer end-layer step))
                    rounds)))

  (test-case "a booster's feature types are XGBoost's"
    (define b (train dm #:rounds 1 #:params quiet))
    (for ([types (in-list '(("float\0x" "int") ("float" "number")))])
      (refused contract booster-set-feature-types! ("is not \"int\", \"float\"")
               (booster-set-feature-types! b types)))
    (refused contract booster-set-feature-types! () (booster-set-feature-types! b #f))
    (booster-set-feature-types! b '("float" "q"))
    (check-equal? (booster-feature-types b) '("float" "q"))
    (booster-set-feature-types! b '())
    (check-equal? (booster-feature-types b) '()))

  (test-case "the names and types of a dump"
    (define (dump names types)
      (booster-dump model #:feature-names names #:feature-types types))
    (refused contract booster-dump ("\"a\\u0000b\" has a NUL") (dump '("a\0b" "c") '("int" "int")))
    (refused contract booster-dump ("expected a list of strings") (dump '(a b) '("int" "int")))
    (refused contract booster-dump ("is not \"int\"") (dump '("a" "b") '("int" "number")))
    (check-regexp-match #rx"a\\[0\\]<" (car (dump '("a[0]" "b") '("float" "float")))))

  ;; A size that no machine has, so that XGBoost would fail at once, without a byte used.
  (define (with-huge-size document)
    (match-define (list (cons at _)) (regexp-match-positions #rx#"L.......[\1-\377]" document))
    (bytes-append (subbytes document 0 (add1 at))
                  (integer->integer-bytes (expt 2 60) 8 #t #t)
                  (subbytes document (+ at 9))))

  (define (first-half document)
    (subbytes document 0 (quotient (bytes-length document) 2)))

  ;; The left child of the root of the first tree is a node that the tree does not have.
  (define (with-child-900 document)
    (match-define (list (cons _ at) _)
      (regexp-match-positions #rx#"left_children(\":.|.[$]l#L........)" document))
    (define-values (number size)
      (if (regexp-match? #rx#"^{\"" document)
          (values #"900" 1)
          (values (integer->integer-bytes 900 4 #t #t) 4)))
    (bytes-append (subbytes document 0 at) number (subbytes document (+ at size))))

  (define bad-child
    #rx"reason: the model is damaged: tree 0: node 0 has child 900, but the tree has [0-9]+ nodes$")
  (define cut-off #rx"reason: the model is damaged or cut off at byte [0-9]+$")
  (define too-deep #rx"reason: the model has values nested more than 64 deep at byte [0-9]+$")

  (define (check-file-refused file . patterns)
    (check-refused 'read 'load-model (cons "cannot load a model from the file" patterns)
                   (lambda () (load-model file)))
    (check-refused 'read 'train (cons "#:from is not a model that training can continue" patterns)
                   (lambda () (train dm #:rounds 1 #:from file #:params quiet))))

  (test-case "a damaged model is refused by the function that loads it"
    (define ubj (booster->model-bytes model))
    (define json (booster->model-bytes model #:format "json"))
    (define snapshot (booster->bytes model))
    (define (nested start)
      (bytes-append #"{\"learner\":" (make-bytes 100000 start)))
    (define at-byte #rx": the model (is damaged|has values nested).* (at byte [0-9]+|nodes)$")
    (for ([(damaged pattern)
           (in-hash (hash (with-huge-size ubj) "reason: the model is damaged or cut off at byte 10"
                          (first-half ubj) cut-off
                          (first-half json) cut-off
                          (car (regexp-split #rx#"[.][0-9]" json)) cut-off
                          (nested 91) too-deep
                          (with-child-900 ubj) bad-child
                          (with-child-900 json) bad-child
                          (regexp-replace #rx#"\"version\":" json #"\"version\"")
                          #rx"reason: Expecting: \":\"[^\n]*$"))])
      (refused read model-bytes->booster ("cannot load a model from the bytes" pattern)
               (model-bytes->booster damaged))
      (refused read train ("#:from is not a model that training can continue" pattern)
               (train dm #:rounds 1 #:from damaged #:params quiet))
      (call-with-temporary-directory
       (lambda (dir)
         (define file (build-path dir "model"))
         (display-to-file damaged file)
         (check-file-refused file pattern)
         (define b (foreign:booster-create))
         (check-exn #rx"^booster-load-model!: "
                    (lambda () (foreign:booster-load-model! b (path->string file)))))))
    (for ([damaged (in-list (list (with-huge-size ubj) (first-half ubj) (nested 91)))])
      (check-exn at-byte
                 (lambda ()
                   (foreign:booster-load-model-from-bytes! (foreign:booster-create) damaged))))
    (for ([(damaged pattern) (in-hash (hash (with-huge-size snapshot) cut-off
                                            (first-half snapshot) cut-off
                                            (with-child-900 snapshot) bad-child))])
      (refused read bytes->booster ("cannot restore a booster from the bytes" pattern)
               (bytes->booster damaged))
      (check-exn at-byte
                 (lambda ()
                   (foreign:booster-unserialize-from-bytes! (foreign:booster-create) damaged)))))

  (test-case "what is no model is refused by the function that loads it"
    (define open (make-bytes 1000000 91))
    (define no-object "reason: the model is neither JSON nor UBJSON")
    (for ([(bs pattern) (in-hash (hash #"" #rx"reason: [^\n]+$"
                                       (make-bytes 200 97) no-object
                                       (bytes-append #"[\"a\"," open) no-object
                                       (bytes-append #"[L" (make-bytes 8 0) open) no-object))])
      (refused read model-bytes->booster ("cannot load a model from the bytes" pattern)
               (model-bytes->booster bs))
      (refused read train ("#:from is not a model that training can continue" pattern)
               (train dm #:rounds 1 #:from bs #:params quiet))
      (refused read bytes->booster ("cannot restore a booster from the bytes" pattern)
               (bytes->booster bs))))

  (test-case "a file that cannot be read is an error with the cause"
    (call-with-temporary-directory
     (lambda (dir)
       (check-file-refused (build-path dir "missing.ubj") #rx"reason: [^\n]*No such file")
       (check-file-refused dir #rx"reason: [^\n]*[Dd]irectory")
       (define locked (build-path dir "locked.ubj"))
       (save-model model locked)
       (file-or-directory-permissions locked 0)
       ;; Root reads it all the same.
       (unless (memq 'read (file-or-directory-permissions locked))
         (check-file-refused locked #rx"reason: [^\n]*Permission denied")))))

  (define (run program . args)
    (check-true (apply system* (find-executable-path program) args)))

  (test-case "a model is read from a pipe"
    (call-with-temporary-directory
     (lambda (dir)
       (for* ([name (in-list '("model.ubj" "model.json"))]
              [load (in-list (list load-model
                                   (lambda (pipe)
                                     (train dm #:rounds 0 #:from pipe #:params quiet))))])
         (define file (build-path dir name))
         (define pipe (build-path dir "pipe"))
         (save-model model file)
         (run "mkfifo" pipe)
         (match-define (list out in _ err control)
           (process* (find-executable-path "sh") "-c" "exec cat \"$0\" > \"$1\"" file pipe))
         (dynamic-wind void
                       (lambda ()
                         (check-equal? (predict (load pipe) dm) (predict model dm) name))
                       (lambda ()
                         (control 'kill)
                         (for-each close-input-port (list out err))
                         (close-output-port in)
                         (delete-file pipe))))))))
