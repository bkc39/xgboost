#lang racket/base

(module+ main
  (require (only-in "private/cuda-library.rkt" cuda-root)
           (only-in "private/cuda-setup.rkt" fetch-now!))
  (define dir (fetch-now! (cuda-root #t)))
  (if dir
      (printf "xgboost: the CUDA library is in ~a\n" dir)
      (exit 1)))
