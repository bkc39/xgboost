#lang racket/base

(module+ test
  (require racket/runtime-path
           rackunit
           "../../main.rkt")

  (define-runtime-module-path-index program "../24-cuda-regression.rkt")

  (when (cuda-available?)
    (check >= (dynamic-require program 'accuracy) 9/10)))
