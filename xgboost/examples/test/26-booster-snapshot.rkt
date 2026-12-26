#lang racket/base

(module+ test
  (require rackunit
           "../../main.rkt"
           "../26-booster-snapshot.rkt")

  (check-equal? note "30")
  (check-true resumed-exactly?)
  (check < (bytes-length (booster->model-bytes begun)) (bytes-length (booster->bytes begun))))
