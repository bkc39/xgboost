#lang racket/base

(module+ test
  (require (only-in racket/path file-name-from-path)
           rackunit
           (only-in setup/getinfo get-info/full))

  (define package (collection-path "xgboost"))

  (define (without-limit info-dir test-dir pattern [prefix ""])
    (define limits ((get-info/full info-dir) 'test-timeouts))
    (for*/list ([path (in-directory test-dir (lambda (_dir) #f))]
                [name (in-value (path->string (file-name-from-path path)))]
                #:when (regexp-match? pattern name)
                #:unless (assoc (string-append prefix name) limits))
      name))

  (define programs (build-path package "examples" "test"))

  (check-equal? (without-limit package (build-path package "tests") #rx"-test[.]rkt$" "tests/") '())
  (check-equal? (without-limit programs programs #rx"^[0-9].*[.]rkt$") '()))
