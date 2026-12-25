#lang racket/base

;; How `cv` draws its folds.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in racket/list append-map count make-list range remove-duplicates take)
           rackunit
           "../main.rkt"
           "cv-data.rkt")

  ;; The folds of `cv` without a round.
  (define (draw X k #:seed [seed 0] #:shuffle? [shuffle? #t] #:stratified? [stratified? #f])
    (cv-result-folds (cv X #:params quiet #:rounds 0 #:folds k #:random-state seed
                         #:shuffle? shuffle? #:stratified? stratified?)))

  (define (within-one? counts)
    (<= (- (apply max counts) (apply min counts)) 1))

  (define (rows-of size)
    (dmatrix (take rows size)
             #:labels (take labels size)))

  (test-case "ten rows are drawn into the same three folds everywhere"
    (check-equal? (draw (rows-of 10) 3) '((0 3 4 7) (2 6 9) (1 5 8))))

  (test-case "every row is tested once, in folds of sizes within one, the larger first"
    (for* ([size (in-list '(2 3 10 17 60))]
           [k (in-list '(2 3 7 60))]
           #:when (<= k size)
           [shuffle? (in-list '(#t #f))]
           [seed (in-list '(0 1 2147483647))])
      (define folds (draw (rows-of size) k #:seed seed #:shuffle? shuffle?))
      (define fold-sizes (map length folds))
      (check-equal? (length folds) k)
      (check-equal? (sort (apply append folds) <) (range size))
      (check-true (within-one? fold-sizes))
      (check-equal? fold-sizes (sort fold-sizes >))
      (check-equal? folds (for/list ([fold (in-list folds)]) (sort fold <)))
      (unless shuffle?
        (check-equal? (apply append folds) (range size)))))

  (test-case "the seed decides the folds"
    (define by-seed
      (for/list ([seed (in-range 20)]) (draw data 3 #:seed seed)))
    (check-equal? (length (remove-duplicates by-seed)) 20)
    (check-equal? (draw data 3 #:seed 7) (list-ref by-seed 7)))

  (test-case "queries stay whole, in folds whose numbers of queries are within one"
    (define data (ranking-data (range n)))
    (for* ([k (in-list '(2 5 12))]
           [seed (in-list '(0 1 2))]
           [shuffle? (in-list '(#t #f))])
      (define folds (draw data k #:seed seed #:shuffle? shuffle?))
      (define queries (map queries-of folds))
      (check-equal? folds (for/list ([fold (in-list queries)]) (append-map query-rows fold)))
      (check-equal? (sort (apply append queries) <) (range 12))
      (check-true (within-one? (map length queries)))
      (unless shuffle?
        (check-equal? (apply append queries) (range 12)))))

  (test-case "stratified folds and their classes are of sizes within one"
    (for* ([labels (in-list (list classes
                                  (append (make-list 41 2) (make-list 14 0) (make-list 5 7))
                                  (cons 1 (make-list 59 0))))]
           [k (in-list '(2 3 7))]
           [seed (in-list '(0 1 2))]
           [shuffle? (in-list '(#t #f))])
      (define folds
        (draw (dmatrix rows #:labels labels) k
              #:seed seed #:shuffle? shuffle? #:stratified? #t))
      (check-equal? (sort (apply append folds) <) (range n))
      (check-true (within-one? (map length folds)))
      (for ([class (in-list (remove-duplicates labels))])
        (define sizes
          (for/list ([fold (in-list folds)])
            (count (lambda (label) (= label class)) (values-at labels fold))))
        (check-true (within-one? sizes)))))

  (test-case "stratified folds without a shuffle are scikit-learn's"
    (define data (dmatrix (take rows 11) #:labels '(1 0 1 1 2 0 1 0 0 1 2)))
    (check-equal? (draw data 3 #:shuffle? #f #:stratified? #t)
                  '((0 1 2 4) (3 5 6 10) (7 8 9)))
    (define four (dmatrix (take rows 4) #:labels '(1 1 1 0)))
    (check-equal? (draw four 2 #:shuffle? #f #:stratified? #t) '((0 1) (2 3)))
    (check-not-equal? (draw data 3 #:stratified? #t) (draw data 3 #:shuffle? #f #:stratified? #t)))

  (test-case "0.0 and -0.0 are one class"
    (define (folds-of zero)
      (define labels (list 0.0 zero 1.0 zero 0.0 1.0 zero 1.0))
      (draw (dmatrix (take rows 8) #:labels labels) 5 #:stratified? #t))
    (check-equal? (folds-of -0.0) (folds-of 0.0)))

  (test-case "the current random numbers are neither used nor changed"
    (define (folds-and-next seed)
      (random-seed seed)
      (define folds
        (append (draw data 3) (draw (dmatrix rows #:labels classes) 3 #:stratified? #t)))
      (cons folds (random)))
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (define with-1 (folds-and-next 1))
      (define with-2 (folds-and-next 2))
      (check-equal? (car with-1) (car with-2))
      (random-seed 1)
      (check-equal? (cdr with-1) (random)))))
