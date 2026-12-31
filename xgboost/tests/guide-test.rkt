#lang racket/base

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list append* count first last remove-duplicates second)
           (only-in racket/match match-define)
           rackunit
           "chapter.rkt")

  (test-case "Getting Started"
    (call-with-chapter
     "getting-started"
     (lambda (ev)
       (check >= (ev '(accuracy fit)) 9/10)
       (check-equal? (ev '(xgb-classifier-predict-proba loaded test))
                     (ev '(xgb-classifier-predict-proba fit test)))
       (check-equal? (ev '(xgb-classifier-result-classes loaded)) '("B" "M"))
       (check < (ev '(booster-boosted-rounds (xgb-classifier-result-booster fit))) 500))))

  (test-case "Fits, train and cv"
    (call-with-chapter
     "choosing"
     (lambda (ev)
       (ev '(define d (dmatrix patients #:labels "response")))
       (check < (ev '(apply max (map (compose1 abs -) (predict longer d) (predict model d)))) 5)
       (check-regexp-match
        #rx"train-mae.*train-rmse"
        (ev '(booster-eval-one-iter
              (train d #:rounds 1 #:params '((eval_metric . "mae")) #:eval-metric "rmse")
              0
              (list (cons "train" d)))))
       (check-equal? (ev '(predict (train d #:eta 0.01 #:params '((learning_rate . 0.3))) d))
                     (ev '(predict (train d #:eta 0.3) d)))
       (ev '(require racket/list))
       (ev '(define-values (rows valid-rows) (split-at (dmatrix->list d) 221)))
       (ev '(define-values (ys valid-ys) (split-at (dmatrix-label d) 221)))
       (ev '(define stopped (xgb-regressor-fit rows ys
                                               #:n-estimators 200
                                               #:eval-set (list (cons valid-rows valid-ys))
                                               #:early-stopping-rounds 5
                                               #:verbose-eval #f)))
       (ev '(define booster (xgb-regressor-result-booster stopped)))
       (check-equal? (ev '(xgb-regressor-predict stopped rows))
                     (ev '(predict booster rows #:iteration-range 'best)))
       (check-not-equal? (ev '(xgb-regressor-predict stopped rows)) (ev '(predict booster rows)))
       (check-equal? (ev '(dataset-table-row-count patients)) 442)
       (check-equal? (ev '(length (booster-feature-names model))) 10)
       (check-equal? (ev '(booster-boosted-rounds longer)) 60)
       (check-exn exn:fail:contract? (lambda () (ev '(predict model patients))))
       (check-exn #rx"this is for a fit"
                  (lambda () (ev '(cv patients #:labels "response" #:params params)))))))

  (test-case "Data"
    (call-with-chapter
     "data"
     #:errors '(#rx"#:labels has a missing value" #rx"Guest" #rx"is inside a bin"
                #rx"cannot be sliced")
     (lambda (ev)
       (check-equal? (ev '(dataset-table-row-count air)) 153)
       (define by-list (ev '(dmatrix->list by-list)))
       (check-equal? (length by-list) 153)
       (check-equal? (ev '(dmatrix->list by-number)) by-list)
       (check-equal? (ev '(dmatrix->list by-vector)) by-list)
       (check-equal? (ev '(dmatrix-label by-frame)) (map second by-list))
       (define table-days
         (ev '(dmatrix->list
               (dmatrix-slice (dmatrix air #:columns '("ozone" "solar-r" "wind")) '(3 4 5)))))
       (check-equal? (ev '(dmatrix->list by-row)) table-days)
       (check-equal? (ev '(dmatrix->list by-column)) table-days)
       (check-equal? (ev '(dmatrix->list from-file))
                     (ev '(dmatrix->list
                           (dmatrix-slice (dmatrix air #:columns '("wind" "temp")) '(0 1)))))
       (check-equal? (ev '(dmatrix->list (dmatrix coded #:missing -1))) (ev 'sun))
       (check-equal? (ev '(count (lambda (row) (nan? (first row))) sun)) 7)
       (check-equal? (ev '(dmatrix-rows dtrain)) (- 153 37))
       (check-equal? (ev '(dmatrix-label (uri->dmatrix "ozone.dmatrix")))
                     (ev '(dmatrix-label dtrain)))
       (check-equal? (ev '(dmatrix-feature-names two-labels)) '("month" "day"))
       (check-equal? (ev '(map first (dmatrix-label two-labels))) (map first by-list))
       (check-equal? (ev '(map dmatrix-rows (list dtest dfit))) '(29 87))
       (check-equal? (ev '(predict by-bins dnew)) (ev '(predict by-bins new)))
       (ev '(define rows-model
              (train (dmatrix seen #:labels seen-temps) #:rounds 3 #:params '((max-bin . 16)))))
       (check-equal? (ev '(booster-dump by-bins)) (ev '(booster-dump rows-model)))
       (check-true (ev '(equal? (xgb-regressor-predict fit new) (predict by-bins new)))))))

  (test-case "Training"
    (call-with-chapter
     "training"
     (lambda (ev)
       (check-equal? (ev '(+ 21 (booster-best-iteration stopped)))
                     (ev '(booster-boosted-rounds stopped)))
       (ev '(require (only-in polars column-names)))
       (check-not-false
        (member "valid-rmse"
                (ev '(column-names (eval-history->dataframe (booster-eval-history stopped))))))
       (ev '(require xgboost/tests/drawn))
       (define texts (ev '(drawn-texts (plot-eval-history stopped #:metric "rmse"))))
       (for ([text (in-list '("train" "valid" "best round" "rmse"))])
         (check-not-false (member text texts) text))
       (define after-best
         (ev '(let ([rounds (booster-best-iteration stopped)])
                (for/list ([set (in-list '("train" "valid"))])
                  (~> stopped booster-eval-history (dict-ref set) (dict-ref "rmse") (drop rounds))))))
       (check < (last (first after-best)) (first (first after-best)))
       (check > (last (second after-best)) (first (second after-best)))
       (check < (ev '(booster-boosted-rounds early)) 1000)
       (ev '(define table (load-dataset-table 'diabetes)))
       (define (history X evaluation-set . options)
         (ev `(booster-eval-history (train ,X #:rounds 2 #:verbose-eval #f ,@options
                                           #:evals (list (cons "set" ,evaluation-set))))))
       (check-equal? (history 'table 'table '#:labels "response") (history 'patients 'patients))
       (check-exn #rx"has nowhere to carry labels; make it a DMatrix"
                  (lambda ()
                    (history '(dmatrix->list patients) '(dmatrix->list patients)
                             '#:labels '(dmatrix-label patients))))
       (check-equal? (ev '(booster-boosted-rounds final))
                     (ev '(length (cdr (first (cv-result-scores scores))))))
       (check-equal? (ev '(map booster-boosted-rounds (list model longer))) '(50 75))
       (check < (ev '(log-error "reg:squaredlog1perror")) (ev '(log-error "reg:squarederror")))
       (check-equal? (ev '(dmatrix-cols two-targets)) 9)
       (check-equal? (ev '(map (compose1 length booster-dump) (list by-target at-once)))
                     '(100 50))
       (check-equal? (ev '(xgb-regressor-predict both table)) (ev '(predict at-once two-targets)))
       (check-equal? (ev '(xgb-classifier-result-classes by-size)) '(high low))
       (check-equal? (length (remove-duplicates (ev 'sizes))) 4)
       (define (agreeing predicted)
         (count equal? (append* predicted) (append* (ev 'sizes))))
       (check > (agreeing (ev '(xgb-classifier-predict by-size table))) (* 9/10 2 442)))))

  (test-case "Prediction"
    (call-with-chapter
     "prediction"
     #:errors '(#rx"predict: X does not have the model's feature names.*unexpected: .*\"cultivar\"")
     (lambda (ev)
       (check-equal? (ev '(predictions-shape all)) '(178 3))
       (for ([halves (in-list (ev 'both-halves))]
             [whole (in-list (ev '(predict alcohol X)))])
         (check-= halves whole 1e-5))
       (check-= (ev 'inside) 105 2)
       (check-equal? (ev '(length ranges)) 111)
       (define (share-inside rounds depth)
         (ev `(let ([model (train (dmatrix-slice patients training-rows)
                                  #:objective "reg:normal"
                                  #:rounds ,rounds
                                  #:max-depth ,depth
                                  #:eta 0.1)])
                (/ (for/sum ([row (in-list (predict model test))]
                             [response (in-list (dmatrix-label test))])
                     (define half (* 1.96 (exp (/ (second row) 2))))
                     (if (<= (abs (- response (first row))) half) 1 0))
                   111.0))))
       (check-= (share-inside 50 2) 0.95 0.02)
       (check-= (share-inside 100 3) 0.88 0.02)
       (check-true (ev '(for/and ([row (in-list (predict expectiles test))]) (apply < row)))))))

  (test-case "Models"
    (call-with-chapter
     "models"
     (lambda (ev)
       (check-equal? (ev '(booster-attr (model-bytes->booster (booster->model-bytes model))
                                        "trained-on"))
                     "diabetes")
       (ev '(require (only-in polars ref series->list)))
       (define (root-cell name)
         (ev `(first (series->list (ref (trees->dataframe model) ,name)))))
       (match-define (list* _ feature split children)
         (regexp-match #px"^0:\\[(\\w+)<(\\S+)\\] yes=(\\d+),no=(\\d+),missing=(\\d+)"
                       (ev '(first (booster-dump model)))))
       (check-equal? (map root-cell '("ID" "Feature" "Yes" "No" "Missing"))
                     (list* "0-0" feature (map (lambda (node) (string-append "0-" node)) children)))
       (check-= (root-cell "Split") (string->number split) 1e-6)
       (check-true (ev '(equal? (predict restored patients) (predict model patients))))
       (ev '(define own-gains
              (booster-feature-score (xgb-regressor-result-booster fit) #:importance-type "gain")))
       (ev '(define gain-by-name
              (map cons
                   (hash-ref own-gains 'features)
                   (f32vector->list (hash-ref own-gains 'scores)))))
       (ev '(define total (apply + (map cdr gain-by-name))))
       (for ([name (in-list (ev '(booster-feature-names model)))]
             [importance (in-list (ev '(xgb-regressor-result-feature-importances fit)))])
         (check-= importance
                  (ev `(/ (cdr (or (assoc ,name gain-by-name) '(#f . 0))) total))
                  1e-6))
       (ev '(require xgboost/tests/drawn))
       (define texts (ev '(drawn-texts (plot-importance model #:importance-type "gain"))))
       (for ([name (in-list (ev '(hash-ref gains 'features)))])
         (check-not-false (member name texts) name))
       (define tree-texts (ev '(drawn-texts (plot-tree survival))))
       (check-not-false (member "sex in {Female}" tree-texts))
       (check-equal? (ev '(last (xgb-classifier-result-classes survival))) "Yes")
       (ev '(define plain
              (train (dmatrix->list patients) #:labels (dmatrix-label patients) #:rounds 1)))
       (define names (ev '(dmatrix-feature-names patients)))
       (define (first-split . options)
         (cadr (regexp-match #rx"\\[([^<]+)<" (ev `(first (booster-dump plain ,@options))))))
       (check-regexp-match #rx"^f[0-9]$" (first-split))
       (define named-once (first-split '#:feature-names `',names
                                       '#:feature-types `',(map (lambda (_) "float") names)))
       (check-not-false (member named-once names))
       (check-regexp-match #rx"^f[0-9]$" (first-split))
       (ev `(booster-set-feature-names! plain ',names))
       (check-equal? (first-split) named-once))))

  (test-case "Process Settings and the GPU"
    (call-with-chapter
     "config"
     (lambda (ev)
       (check-regexp-match #rx"max_dept.*not used" (ev '(car messages)))
       (check-equal? (ev '(length messages)) 1)
       (check-equal? (ev '(xgboost-global-config)) (ev 'saved))))))
