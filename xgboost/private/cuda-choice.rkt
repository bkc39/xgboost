#lang racket/base

;; Which CUDA library fits the machine.

(require (only-in racket/list index-where last)
         (only-in racket/string string-join)
         (only-in "cuda-wheel.rkt"
                  cuda-wheel-cuda
                  cuda-wheel-driver
                  cuda-wheel-name
                  cuda-wheel-oldest-gpu
                  current-cuda-wheels
                  runs-with?
                  version->string))

(provide (struct-out machine)
         first-gpu-problem
         fits?
         fitting-wheel
         gpus-too-old?
         machine-problem)

;; version: of CUDA, from the driver; gpus: ten times the compute capability of
;; each visible GPU, in the order of CUDA's device numbers
(struct machine (version gpus) #:transparent)

(define (oldest-gpu)
  (cuda-wheel-oldest-gpu (car (current-cuda-wheels))))

(define (usable-gpu? gpu)
  (>= gpu (oldest-gpu)))

(define (usable-gpus found)
  (filter usable-gpu? (machine-gpus found)))

(define (gpus-too-old? found)
  (null? (usable-gpus found)))

;; A GPU that no library has code for has no say.
(define (fits? wheel found)
  (and (runs-with? wheel (machine-version found))
       (not (gpus-too-old? found))
       (for/and ([gpu (in-list (usable-gpus found))])
         (>= gpu (cuda-wheel-oldest-gpu wheel)))))

(define (fitting-wheel found)
  (for/last ([wheel (in-list (current-cuda-wheels))]
             #:when (fits? wheel found))
    wheel))

(define (capability->string gpu)
  (format "~a.~a" (quotient gpu 10) (remainder gpu 10)))

;; -> why no wheel fits
(define (machine-problem found)
  (define wheel (car (current-cuda-wheels)))
  (if (gpus-too-old? found)
      (format (string-append "it needs a GPU of compute capability ~a or later, but this machine has ~a: "
                             "train on the CPU; XGBOOST_DEVICE=cpu ends this message")
              (capability->string (oldest-gpu))
              (string-join (map capability->string (machine-gpus found)) ", "))
      (format (string-append "the NVIDIA driver supports CUDA ~a, but the library needs CUDA ~a.0 "
                             "(driver ~a) or later: update the driver")
              (version->string (machine-version found))
              (cuda-wheel-cuda wheel)
              (cuda-wheel-driver wheel))))

;; -> a warning if the device "cuda" is a GPU that is too old, or #f
(define (first-gpu-problem found)
  (define gpus (machine-gpus found))
  (define usable (index-where gpus usable-gpu?))
  (and usable
       (positive? usable)
       (format (string-append "the device \"cuda\" is GPU 0, of compute capability ~a, and the library "
                              "needs ~a or later: train on \"cuda:~a\"")
               (capability->string (car gpus))
               (capability->string (oldest-gpu))
               usable)))
