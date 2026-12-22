#lang racket/base

;; racket scripts/release/false-cuda-library.rkt
;; puts files of the pinned sizes, which the loader refuses, where the CUDA library goes.

(require (only-in racket/file make-parent-directory*)
         (only-in "../../xgboost/private/cuda-library.rkt"
                  cuda-dir
                  cuda-root
                  cuda-wheel-members
                  current-cuda-wheel
                  wheel-member-path
                  wheel-member-size))

(module+ main
  (for ([member (in-list (cuda-wheel-members (current-cuda-wheel)))])
    (define file (build-path (cuda-dir (cuda-root #t)) (wheel-member-path member)))
    (make-parent-directory* file)
    (call-with-output-file* file
                            #:exists 'truncate
                            (lambda (out) (file-truncate out (wheel-member-size member))))))
