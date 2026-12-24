#lang racket/base

;; Small helpers shared by the narrative examples.  These stand in for the
;; "batteries" a Python user gets from scikit-learn — a dataset loader and a
;; train/test split — so the examples can read like a line-for-line translation
;; of the upstream XGBoost quickstart.
;;
;; The datasets are the copies in data/: nothing here uses the network.

(require racket/list
         racket/port
         racket/runtime-path
         racket/string)

(provide load-iris
         load-diabetes
         load-bikes
         load-veteran
         train-test-split)

(define-runtime-path iris-file "data/iris.csv")

(define species->label
  (hash "Iris-setosa"     0
        "Iris-versicolor" 1
        "Iris-virginica"  2))

;; Parse the iris CSV text into (values X y): X is a list of 4-element feature
;; lists, y is a list of integer class labels.  Trivial parse — iris has no
;; quoting or embedded commas.
(define (parse-iris text)
  (for/fold ([xs '()] [ys '()] #:result (values (reverse xs) (reverse ys)))
            ([line (in-list (string-split text "\n"))]
             #:when (positive? (string-length (string-trim line))))
    (define cols (string-split (string-trim line) ","))
    (values (cons (map string->number (take cols 4)) xs)
            (cons (hash-ref species->label (list-ref cols 4)) ys))))

;; load-iris : -> (values X y)
;; Mirrors sklearn's `data = load_iris()` / `data['data'], data['target']`.
(define (load-iris)
  (parse-iris (call-with-input-file iris-file port->string)))

;; The following loaders read three small public regression/survival datasets
;; that several objective-focused examples share.  Each returns the data rows
;; with the header dropped, leaving the per-example feature/label shaping to the
;; example itself.

(define-runtime-path diabetes-file "data/diabetes.tsv")
(define-runtime-path bikes-file    "data/bike-sharing-daily.csv")
(define-runtime-path veteran-file  "data/veteran.csv")

;; Read a delimited text file into rows of raw string cells, dropping the header
;; row and tolerating either LF or CRLF line endings.
(define (read-delimited path sep)
  (define text (call-with-input-file path port->string))
  (define rows
    (for/list ([line (in-list (regexp-split #rx"[\r\n]+" text))]
               #:when (positive? (string-length (string-trim line))))
      (string-split line sep)))
  (cdr rows))

;; load-diabetes : -> (listof (listof real?))
;; The Stanford LARS diabetes dataset (442 rows): 10 features then the
;; continuous target Y.  Tab-separated.
(define (load-diabetes)
  (for/list ([r (in-list (read-delimited diabetes-file "\t"))])
    (map string->number r)))

;; load-bikes : -> (listof (listof real?))
;; UCI Bike Sharing daily counts (731 rows, file/chronological order): 11
;; features then the daily count `cnt`.  Comma-separated.
(define (load-bikes)
  (for/list ([r (in-list (read-delimited bikes-file ","))])
    (map string->number r)))

;; load-veteran : -> (listof (listof string?))
;; Veterans' lung-cancer survival data (137 rows) as raw string cells, since
;; the `celltype` column is categorical and the example one-hot-encodes it.
;; Columns: rownames trt celltype time status karno diagtime age prior.
(define (load-veteran)
  (read-delimited veteran-file ","))

;; train-test-split : X y [#:test-size frac] [#:seed seed]
;;                 -> (values X-train X-test y-train y-test)
;; Mirrors sklearn's train_test_split argument and return order.  The split is
;; a seeded shuffle so examples are reproducible (sklearn's is random).
(define (train-test-split X y #:test-size [test-size 0.2] #:seed [seed 0])
  (unless (= (length X) (length y))
    (error 'train-test-split "X and y must have the same length"))
  (define rng (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator rng])
    (random-seed seed)
    (define n (length X))
    (define n-test (inexact->exact (round (* test-size n))))
    (define test-set
      (for/hash ([i (in-list (take (shuffle (range n)) n-test))])
        (values i #t)))
    ;; Tag each (row . label) with its original index, then split once.
    (define tagged
      (for/list ([row (in-list X)] [lbl (in-list y)] [i (in-naturals)])
        (list i row lbl)))
    (define-values (test train)
      (partition (lambda (e) (hash-ref test-set (car e) #f)) tagged))
    (values (map cadr train) (map cadr test)
            (map caddr train) (map caddr test))))

(module+ test
  (require rackunit)

  (test-case "load-iris reads the bundled copy and opens no connection"
    (define connections '())
    (define guard
      (make-security-guard (current-security-guard)
                           void
                           (lambda (_who host _port _mode)
                             (set! connections (cons host connections))
                             (error "no network"))))
    (define-values (X y)
      (parameterize ([current-security-guard guard])
        (load-iris)))
    (check-equal? connections '())
    (check-equal? (length X) 150)
    (for ([row (in-list X)])
      (check-equal? (length row) 4)
      (check-true (andmap real? row)))
    (check-equal? y (append (make-list 50 0) (make-list 50 1) (make-list 50 2)))))
