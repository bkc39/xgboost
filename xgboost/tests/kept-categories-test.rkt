#lang racket/base

;; A booster keeps the categories that it has parsed. After every call that changes the
;; model, tables are read by the new ones.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in datasets/core dataset-table)
           (only-in ffi/vector make-f32vector)
           (only-in racket/dict dict-ref in-dict)
           (only-in racket/list make-list)
           rackunit
           (prefix-in foreign: "../foreign.rkt")
           "../main.rkt"
           "categorical-table.rkt"
           "fixtures.rkt")

  (define key "xgboost-rkt:categories")
  (define table (columns->table toy))

  (define (fit-by categories)
    (fit table #:categorical (list (cons "color" categories))))

  ;; They read "red" as code 2 and code 0.
  (define ascending (fit-by '("blue" "green" "red")))
  (define descending (fit-by '("red" "green" "blue")))

  (define (copy model)
    (bytes->booster (booster->bytes model)))

  (define (predictions model)
    (list (predict model table) (inplace-predict model table)))

  ;; A copy of `model` that has parsed its categories.
  (define (used model)
    (define b (copy model))
    (predictions b)
    b)

  (define (check-same-reading b model)
    (check-equal? (booster-categories b) (booster-categories model))
    (check-equal? (booster-feature-types b) (booster-feature-types model))
    (check-equal? (predictions b) (predictions model)))

  (test-case "the categories are parsed once"
    (define b (used ascending))
    (define (own) (dict-ref (booster-categories b) "color"))
    (check-eq? (own) (own)))

  (test-case "a model that is loaded brings its categories"
    (define bytes (booster->model-bytes descending))
    (define snapshot (booster->bytes descending))
    (call-with-temporary-directory
     (lambda (dir)
       (define file (build-path dir "model.ubj"))
       (save-model descending file)
       (for ([(how load!)
              (in-dict
               (list (cons "file" (lambda (b) (foreign:booster-load-model! b file)))
                     (cons "bytes" (lambda (b) (foreign:booster-load-model-from-bytes! b bytes)))
                     (cons "snapshot"
                           (lambda (b) (foreign:booster-unserialize-from-bytes! b snapshot)))))])
         (with-check-info (['loaded how])
           (define b (used ascending))
           (load! b)
           (check-same-reading b descending))))))

  (test-case "a model of numbers replaces one with categories, and the reverse"
    (define numbers (fit (dataset-table '("color" "size") (list sizes sizes))))
    (define b (used ascending))
    (foreign:booster-load-model-from-bytes! b (booster->model-bytes numbers))
    (check-equal? (booster-categories b) '())
    (check-exn #rx"a column that is not numeric, where the model has numbers"
               (lambda () (predict b table)))
    (define c (copy numbers))
    (check-equal? (booster-categories c) '())
    (foreign:booster-load-model-from-bytes! c (booster->model-bytes ascending))
    (check-same-reading c ascending))

  (test-case "the attribute that is set or deleted counts"
    (define b (used ascending))
    (foreign:booster-set-attr! b key (booster-attr descending key))
    (check-equal? (booster-categories b) (booster-categories descending))
    (define (red) (predict b (columns->table '(("color" "red") ("size" 1.0)))))
    (check-equal? (red) (predict ascending '((0 1.0)) #:validate-features? #f))
    (foreign:booster-set-attr! b key (booster-attr ascending key))
    (check-same-reading b ascending)
    (booster-set-attr! b "note" "x")
    (check-same-reading b ascending)
    (foreign:booster-set-attr! b key "{}")
    (check-exn #rx"attribute xgboost-rkt:categories" (lambda () (predict b table)))
    (foreign:booster-set-attr! b key (booster-attr ascending key))
    (check-same-reading b ascending)
    (booster-delete-attr! b key)
    (check-equal? (booster-categories b) '())
    (check-exn #rx"a column that is not of codes" (lambda () (predict b table)))
    (check-equal? (predict b '((2 1.0))) (predict ascending '((2 1.0)) #:validate-features? #f)))

  (test-case "the types that are set count"
    (define b (copy ascending))
    (booster-delete-attr! b key)
    (define codes (columns->codes toy (booster-categories ascending)))
    (define fraction '((1.5 1.0)))
    (check-equal? (predict b codes) (predict ascending table))
    (check-exn #rx"has a code that is not an integer" (lambda () (predict b fraction)))
    (booster-set-feature-types! b '("float" "float"))
    (check-equal? (length (predict b fraction)) 1)
    (booster-set-feature-types! b '("c" "float"))
    (check-exn #rx"has a code that is not an integer" (lambda () (inplace-predict b fraction))))

  (test-case "a reset and new parameters keep the categories"
    (define b (used ascending))
    (booster-reset! b)
    (check-same-reading b ascending)
    (booster-set-param! b 'eta 0.5)
    (booster-set-config! b (booster-config ascending))
    (check-same-reading b ascending))

  (test-case "the first round gives a model its categories"
    (define dm (dmatrix table #:labels toy-labels #:categorical #t))
    (define ones (make-f32vector 12 1.0))
    (for ([round! (in-list (list booster-update-one-iter!
                                 (lambda (b i data) (booster-train-one-iter! b i data ones ones))))])
      (define b (fit (dmatrix (columns->codes toy (booster-categories ascending))
                              #:labels toy-labels
                              #:feature-names '("color" "size"))
                     #:rounds 0))
      (check-equal? (booster-categories b) '())
      (round! b 0 dm)
      (check-equal? (booster-categories b) (booster-categories ascending))
      (check-equal? (predict b table) (predict b dm))))

  (test-case "a slice and a continued model have their own"
    (define b (used ascending))
    (define slice (booster-slice b 0 3))
    (define grown (fit table #:from b))
    (define untouched (used ascending))
    (foreign:booster-load-model-from-bytes! b (booster->model-bytes descending))
    (check-same-reading b descending)
    (check-same-reading slice ascending)
    (check-equal? (booster-categories grown) (booster-categories ascending))
    (check-equal? (predict grown table) (predict (fit table #:from untouched) table))
    (check-equal? (booster-boosted-rounds grown) 6)
    (foreign:booster-set-attr! slice key (booster-attr descending key))
    (check-equal? (booster-categories slice) (booster-categories descending))
    (check-same-reading untouched ascending))

  (define (results-of threads)
    (for/list ([(t result) (in-dict threads)])
      (check-not-false (sync/timeout 60 t))
      (unbox result)))

  (test-case "threads that predict at once with a new model agree"
    (define expected (predictions ascending))
    (define b (copy ascending))
    (define threads
      (for/list ([_ (in-range 4)])
        (define result (box #f))
        (cons (thread (lambda ()
                        (set-box! result
                                  (for/and ([_ (in-range 20)])
                                    (equal? (predictions b) expected))))
                      #:pool 'own)
              result)))
    (check-equal? (results-of threads) (make-list 4 #t)))

  (test-case "threads that read while another changes the categories see either"
    (define b (copy ascending))
    (define either (map booster-categories (list ascending descending)))
    (define readers
      (for/list ([_ (in-range 3)])
        (define result (box #f))
        (cons (thread (lambda ()
                        (set-box! result
                                  (for/and ([_ (in-range 200)])
                                    (begin0 (pair? (member (booster-categories b) either))
                                            (sleep 0))))))
              result)))
    (for* ([_ (in-range 100)]
           [model (in-list (list descending ascending))])
      (foreign:booster-set-attr! b key (booster-attr model key))
      (sleep 0))
    (check-equal? (results-of readers) (make-list 3 #t))
    (check-same-reading b ascending)))
