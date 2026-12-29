#lang racket/base

;; racket scripts/release/false-cuda-library.rkt
;; puts files of the pinned sizes, which the loader refuses, where the CUDA 12 library goes.

(require (only-in racket/file make-parent-directory*)
         (only-in "../../xgboost/private/cuda-library.rkt" cuda-dir cuda-root)
         (only-in "../../xgboost/private/cuda-wheel.rkt"
                  cuda-wheel-members
                  current-cuda-wheels
                  wheel-member-path
                  wheel-member-size))

(module+ main
  (define wheel (car (current-cuda-wheels)))
  (for ([member (in-list (cuda-wheel-members wheel))])
    (define file (build-path (cuda-dir (cuda-root #t) wheel) (wheel-member-path member)))
    (make-parent-directory* file)
    (call-with-output-file* file
                            #:exists 'truncate
                            (lambda (out) (file-truncate out (wheel-member-size member))))))
