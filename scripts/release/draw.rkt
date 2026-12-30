#lang racket/base

;; racket scripts/release/draw.rkt FILE.png
;; draws a tree of a small model into a file, and fails if that is not a picture.

(require (only-in racket/match match)
         (only-in xgboost dmatrix train)
         (only-in xgboost/plot plot-tree))

(define file
  (match (current-command-line-arguments)
    [(vector file) file]))

(define model
  (train (dmatrix '((1.0 2.0) (2.0 1.0) (3.0 0.5) (0.5 3.0)) #:labels '(3.5 3.5 6.5 2.0))
         #:rounds 1
         #:params '((min_child_weight . 0))
         #:verbosity 0))
(void (plot-tree model #:out-file file))
(unless (regexp-match? #rx#"^\211PNG" (call-with-input-file file (lambda (in) (read-bytes 8 in))))
  (raise-user-error 'draw "~a is not a PNG file" file))
(printf "drew a tree of ~a bytes\n" (file-size file))
