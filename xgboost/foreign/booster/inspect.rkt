#lang racket/base

;; Booster inspection: attributes, string feature info, model dumps, feature
;; importance scores, and per-iteration evaluation lines.

(require ffi/vector
         (only-in racket/list filter-map)
         (only-in racket/match match match-define)
         racket/string
         "../error.rkt"
         "../raw/booster.rkt"
         (only-in "../structs.rkt" booster-impl-line-capacity set-booster-impl-line-capacity!)
         (only-in "derived.rkt" change-info!)
         (only-in "kept-predictions.rkt" end-use! follow-margin! start-use!))

(provide booster-set-attr!
         booster-delete-attr!
         booster-get-attr
         booster-get-attr-names
         booster-set-feature-info!
         booster-get-feature-info
         booster-dump-model
         booster-dump-model-with-features
         booster-feature-score
         booster-eval-one-iter
         parse-eval-line
         parse-metric
         string->score)

(define (booster-set-attr! h key value)
  (xgb-check 'booster-set-attr!
             (change-info! h (lambda () (xgb-booster-set-attr/raw h key value)))))

(define (booster-delete-attr! h key)
  (xgb-check 'booster-delete-attr!
             (change-info! h (lambda () (xgb-booster-delete-attr/raw h key)))))

(define (booster-get-attr h key)
  (define-values (rc len found)
    (xgb-probe 'booster-get-attr
               (xgb-booster-get-attr/raw h key 0 (make-bytes 0))))
  (cond
    [(and (= rc xgb-ok) (zero? found)) #f]
    [(= rc xgb-ok) ""]
    [else
     (define buf (make-bytes len))
     (define-values (len2 found2)
       (xgb-check 'booster-get-attr (xgb-booster-get-attr/raw h key len buf)))
     (cond
       [(zero? found2) #f]
       [else (bytes->string/utf-8 buf #f 0 len2)])]))

(define (booster-get-attr-names h)
  (copy-nul-separated-result
   'booster-get-attr-names
   (lambda (capacity buf)
     (xgb-booster-get-attr-names/raw h capacity buf))))

(define (booster-set-feature-info! h field vals)
  (xgb-check 'booster-set-feature-info!
             (change-info! h (lambda () (xgb-booster-set-str-feature-info/raw h field vals)))))

(define (booster-get-feature-info h field)
  (copy-nul-separated-result
   'booster-get-feature-info
   (lambda (capacity buf)
     (xgb-booster-get-str-feature-info/raw h field capacity buf))))

(define (booster-dump-model h #:format [fmt "text"] #:with-stats? [stats? #f])
  (copy-nul-separated-result
   'booster-dump-model
   (lambda (capacity buf)
     (xgb-booster-dump-model/raw h fmt (if stats? 1 0) capacity buf))))

(define (booster-dump-model-with-features h feature-names feature-types
                                          #:format [fmt "text"]
                                          #:with-stats? [stats? #f])
  (unless (= (length feature-names) (length feature-types))
    (error 'booster-dump-model-with-features
           "feature name count ~a does not match feature type count ~a"
           (length feature-names)
           (length feature-types)))
  (copy-nul-separated-result
   'booster-dump-model-with-features
   (lambda (capacity buf)
     (xgb-booster-dump-model-with-features/raw h feature-names feature-types
                                               fmt (if stats? 1 0)
                                               capacity buf))))

(define (json-quote-string s)
  (format "~s" s))

(define (feature-score-config importance-type feature-names)
  (define base (format "\"importance_type\":~a"
                       (json-quote-string importance-type)))
  (define names
    (if feature-names
        (format ",\"feature_names\":[~a]"
                (string-join (map json-quote-string feature-names) ","))
        ""))
  (format "{~a~a}" base names))

(define (u64vector->list vec)
  (for/list ([i (in-range (u64vector-length vec))])
    (u64vector-ref vec i)))

(define (booster-feature-score h
                               #:importance-type [importance-type "weight"]
                               #:feature-names [feature-names #f]
                               #:config [config #f])
  (define cfg (or config (feature-score-config importance-type feature-names)))
  (define-values (rc feature-len n-features dim n-scores)
    (xgb-probe 'booster-feature-score
               (xgb-booster-feature-score/raw h cfg
                                              0 (make-bytes 0)
                                              0 (make-u64vector 0)
                                              0 (make-f32vector 0))))
  (cond
    [(= rc xgb-ok)
     (hash 'features '()
           'shape '()
           'scores (make-f32vector 0))]
    [else
     (define feature-buf (make-bytes feature-len))
     (define shape-buf (make-u64vector dim))
     (define score-buf (make-f32vector n-scores))
     (define-values (feature-len2 n-features2 dim2 n-scores2)
       (xgb-check 'booster-feature-score
                  (xgb-booster-feature-score/raw h cfg
                                                 feature-len feature-buf
                                                 dim shape-buf
                                                 n-scores score-buf)))
     (unless (and (= feature-len2 feature-len)
                  (= n-features2 n-features)
                  (= dim2 dim)
                  (= n-scores2 n-scores))
       (error 'booster-feature-score
              "feature score output shape changed during copy"))
     (hash 'features (nul-separated-bytes->strings feature-buf n-features2)
           'shape (u64vector->list shape-buf)
           'scores score-buf)]))

;; `eval-set` is a list of (name . dmatrix) pairs, in the order their
;; metrics should appear in the result line.  Returns a string like
;;   "[<iter>]\t<name>-<metric>:<value>\t..."
;; matching the format XGBoost prints during default training.
(define (booster-eval-one-iter h iter eval-set)
  (match-define (list (cons names dmats) ...) eval-set) ;; noqa
  ;; To follow a margin is a use too, so all of that comes before the uses in order.
  (for ([dm (in-list dmats)])
    (follow-margin! 'booster-eval-one-iter h dm))
  (define uses
    (for/list ([dm (in-list dmats)])
      (start-use! 'booster-eval-one-iter h dm)))
  (define capacity (booster-impl-line-capacity h))
  (define buf (make-bytes capacity))
  (define-values (rc len)
    (xgb-probe 'booster-eval-one-iter
               (xgb-booster-eval-one-iter/raw h iter dmats names capacity buf)))
  ;; The line does not tell the width.
  (for ([use (in-list uses)])
    (end-use! use 0))
  (cond
    [(= rc xgb-ok) (bytes->string/utf-8 buf #f 0 len)]
    [else
     ;; Another call computes every metric again, so leave room for later lines.
     (set-booster-impl-line-capacity! h (* 2 len))
     (booster-eval-one-iter h iter eval-set)]))

;; A number as C++, Python or Racket prints it, or #f.
(define (string->score text)
  (case text
    [("nan" "-nan") +nan.0]
    [("inf") +inf.0]
    [("-inf") -inf.0]
    [else
     (and (regexp-match? #px"^-?[0-9]+([.][0-9]+)?(e[+-]?[0-9]+)?$" text)
          (real->double-flonum (string->number text 10 'number-or-false 'decimal-as-inexact)))]))

(define (parse-metric part)
  (match (regexp-match-positions #rx":[^:]+$" part)
    [(list (cons colon _))
     (cons (substring part 0 colon) (or (string->score (substring part (add1 colon))) +nan.0))]
    [#f #f]))

(define (parse-eval-line line)
  (match-define (cons _round parts) (regexp-split #rx"\t" line))
  (make-immutable-hash (filter-map parse-metric parts)))
