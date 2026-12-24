#lang racket/base

(module+ main
  (require (only-in "private/cuda-setup.rkt" fetch-cuda!))
  (unless (fetch-cuda!)
    (exit 1)))
