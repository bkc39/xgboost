#lang racket/base

;; Booster inspection: attributes, string feature info, model dumps, feature
;; importance scores, and per-iteration evaluation lines.

(require ffi/vector
         racket/string
         "../error.rkt"
         (only-in "../pointer.rkt" cblock->f32vector)
         "../raw/booster.rkt"
         (only-in "kept-predictions.rkt" follow-margin! use-predictions!))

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
         parse-eval-line)

(define (booster-set-attr! h key value)
  (xgb-check 'booster-set-attr!
             (xgb-booster-set-attr/raw h key value)))

(define (booster-delete-attr! h key)
  (xgb-check 'booster-delete-attr!
             (xgb-booster-delete-attr/raw h key)))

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
             (xgb-booster-set-str-feature-info/raw h field vals)))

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

(define (first-u64s vec n)
  (for/list ([i (in-range n)])
    (u64vector-ref vec i)))

(define (booster-feature-score h
                               #:importance-type [importance-type "weight"]
                               #:feature-names [feature-names #f]
                               #:config [config #f])
  (define cfg (or config (feature-score-config importance-type feature-names)))
  ;; As in `copy-bytes-result`, there are calls until one fits.
  (let loop ([feature-capacity 0] [shape-capacity 0] [score-capacity 0])
    (define features (make-bytes feature-capacity))
    (define shape (make-u64vector shape-capacity))
    (define scores (make-f32vector score-capacity))
    (define-values (rc feature-len n-features dim n-scores)
      (xgb-probe 'booster-feature-score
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
(define (booster-eval-one-iter h iter eval-set)
  (define dmats (map cdr eval-set))
  (define names (map car eval-set))
  (define (evaluate capacity buf)
    (for ([dm (in-list dmats)])
      (follow-margin! 'booster-eval-one-iter h dm))
    (use-predictions! h
                      dmats
                      (lambda () (xgb-booster-eval-one-iter/raw h iter dmats names capacity buf))
                      ;; The line does not tell how many values they are.
                      (lambda (_status _len) #f)))
  ;; A typical line is well under 512 bytes, and then there is one evaluation.
  (copy-string-result 'booster-eval-one-iter evaluate 512))

;; Parse a metric line into a hash from "<name>-<metric>" to numeric value.
;; The leading "[<iter>]" token is dropped; any token that is not of the
;; shape "<key>:<number>" is silently skipped.  Greedy `(.*)` on the key
;; means metric names containing additional colons would be misparsed, but
;; XGBoost's built-in metrics never do that.
(define (parse-eval-line line)
  (define parts (regexp-split #rx"\t" line))
  (for/hash ([part (in-list (if (pair? parts) (cdr parts) '()))]
             #:when (regexp-match? #rx":" part))
    (define m (regexp-match #rx"^(.*):([^:]+)$" part))
    (define key (cadr m))
    (define val (string->number (caddr m)))
    (values key (if (real? val) val +nan.0))))
