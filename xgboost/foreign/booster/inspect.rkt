#lang racket/base

;; Booster inspection: attributes, string feature info, model dumps, feature
;; importance scores, and per-iteration evaluation lines.

(require ffi/vector
         (only-in racket/list filter-map)
         (only-in racket/match match match-define)
         racket/string
         "../error.rkt"
         (only-in "../pointer.rkt" cblock->f32vector)
         "../raw/booster.rkt"
         (only-in "../structs.rkt" booster-impl-line-capacity set-booster-impl-line-capacity!)
         (only-in "coefficients.rkt" no-coefficients?)
         (only-in "derived.rkt" change-info!)
         (only-in "kept-predictions.rkt" follow-scores! use-predictions!))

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
  (define-values (value found)
    (copy-bytes-result 'booster-get-attr
                       (lambda (capacity buf)
                         (xgb-booster-get-attr/raw h key capacity buf))))
  (and (positive? found) (bytes->string/utf-8 value)))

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
  (define (raw capacity buf)
    (xgb-booster-dump-model/raw h fmt (if stats? 1 0) capacity buf))
  (if (no-coefficients? h) '() (copy-nul-separated-result 'booster-dump-model raw)))

(define (booster-dump-model-with-features h feature-names feature-types
                                          #:format [fmt "text"]
                                          #:with-stats? [stats? #f])
  (unless (= (length feature-names) (length feature-types))
    (error 'booster-dump-model-with-features
           "feature name count ~a does not match feature type count ~a"
           (length feature-names)
           (length feature-types)))
  (define (raw capacity buf)
    (xgb-booster-dump-model-with-features/raw h feature-names feature-types
                                              fmt (if stats? 1 0)
                                              capacity buf))
  (if (no-coefficients? h)
      '()
      (copy-nul-separated-result 'booster-dump-model-with-features raw)))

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

(define (first-u64s vec n)
  (for/list ([i (in-range n)])
    (u64vector-ref vec i)))

(define (booster-feature-score h
                               #:importance-type [importance-type "weight"]
                               #:feature-names [feature-names #f]
                               #:config [config #f]
                               #:who [who 'booster-feature-score])
  (when (no-coefficients? h)
    (raise-arguments-error who "a linear model has no coefficients before its first round"
                           "booster" h))
  (define cfg (or config (feature-score-config importance-type feature-names)))
  ;; As in `copy-bytes-result`, there are calls until one fits.
  (let loop ([feature-capacity 0] [shape-capacity 0] [score-capacity 0])
    (define features (make-bytes feature-capacity))
    (define shape (make-u64vector shape-capacity))
    (define scores (make-f32vector score-capacity))
    (define-values (rc feature-len n-features dim n-scores)
      (xgb-probe who
                 (xgb-booster-feature-score/raw h cfg
                                                feature-capacity features
                                                shape-capacity shape
                                                score-capacity scores)))
    (cond
      [(= rc xgb-ok)
       (hash 'features (nul-separated-bytes->strings (subbytes features 0 feature-len) n-features)
             'shape (first-u64s shape dim)
             'scores (cblock->f32vector (f32vector->cpointer scores) n-scores))]
      [else (loop feature-len dim n-scores)])))

;; `eval-set` is a list of (name . dmatrix) pairs, in the order their
;; metrics should appear in the result line.  Returns a string like
;;   "[<iter>]\t<name>-<metric>:<value>\t..."
;; matching the format XGBoost prints during default training.
;; `after!` gets the status of each native call, right after it.
(define (booster-eval-one-iter h iter eval-set
                               #:who [who 'booster-eval-one-iter]
                               #:after [after! void])
  (match-define (list (cons names dmats) ...) eval-set) ;; noqa
  (define (evaluate capacity buf)
    (define (raw)
      (define-values (status len)
        (xgb-booster-eval-one-iter/raw h iter dmats names capacity buf))
      (after! status)
      (values status len))
    (for ([dm (in-list dmats)])
      (follow-scores! who h dm))
    (use-predictions! h
                      dmats
                      raw
                      ;; The line does not tell how many values they are.
                      (lambda (_status _len) #f)))
  (define capacity (booster-impl-line-capacity h))
  (define line (copy-bytes-result who evaluate capacity))
  (define len (bytes-length line))
  ;; Another call computes every metric again, so leave room for later lines.
  (when (> len capacity)
    (set-booster-impl-line-capacity! h (* 2 len)))
  (bytes->string/utf-8 line))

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
