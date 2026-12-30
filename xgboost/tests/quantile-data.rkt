#lang racket/base

;; A matrix with more distinct values than bins, and each pair of constructors that
;; makes a DMatrix and a quantile DMatrix from it.

(require (only-in ffi/vector f32vector->list)
         (only-in racket/dict dict-keys dict-values)
         (only-in racket/math nan?)
         "../main.rkt"
         "input-kinds.rkt")

(provide (struct-out maker)
         call-with-options
         cut-of
         every-prediction
         make-plain
         make-quantile
         makers
         quiet
         random-rows
         row->label
         types)

(define quiet '((verbosity . 0) (max_depth . 3) (nthread . 2)))

;; Three numbers, of which some are missing, and a category.
(define types '("q" "q" "q" "c"))

(define (random-rows n #:seed seed #:missing [missing 1/10])
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed seed)
    (define (cell scale)
      (if (< (random) missing) +nan.0 (* scale (- (random) 1/2))))
    (for/list ([_ (in-range n)])
      (list (cell 1.0) (cell 20.0) (cell 1e6) (exact->inexact (random 5))))))

(define (row->label row)
  (for/sum ([cell (in-list row)] [scale (in-list '(1.0 0.1 1e-6 0.5))])
    (if (nan? cell) 1.0 (* cell scale))))

;; options: '((#:labels . (1.0 ...)) ...)
(define (call-with-options f arguments options)
  (define sorted (sort options keyword<? #:key car))
  (keyword-apply f (dict-keys sorted) (dict-values sorted) arguments))

;; plain, quantile: constructors; convert: rows -> their arguments and options.
(struct maker (name plain quantile convert))

(define makers
  (append
   (for/list ([k (in-list data-kinds)])
     (maker (kind-name k)
            dmatrix
            quantile-dmatrix
            (lambda (rows)
              (define-values (X ncol) (kind-input k rows))
              (values (list X) `((#:ncol . ,ncol))))))
   (list (maker 'csr
                csr->dmatrix
                csr->quantile-dmatrix
                (lambda (rows)
                  (define-values (indptr indices entries) (rows->csr rows))
                  (values (list indptr indices entries (length (car rows))) '())))
         (maker 'csc
                csc->dmatrix
                csc->quantile-dmatrix
                (lambda (rows)
                  (define-values (indptr indices entries) (rows->csc rows))
                  (values (list indptr indices entries (length rows)) '())))
         (maker 'columns
                columns->dmatrix
                columns->quantile-dmatrix
                (lambda (rows) (values (list (rows->columns rows)) '()))))))

(define ((make constructor) m rows . options)
  (define-values (arguments own-options) ((maker-convert m) rows))
  (call-with-options (constructor m) arguments (append own-options options)))

(define make-plain (make maker-plain))
(define make-quantile (make maker-quantile))

(define (cut-of dm)
  (define-values (starts cuts) (dmatrix-quantile-cut dm))
  (list starts (f32vector->list cuts)))

(define every-output '(value margin leaf contribs approx-contribs interactions))

(define (every-prediction model dm)
  (define trees-of-vectors?
    (regexp-match? "\"multi_strategy\":\"multi_output_tree\"" (booster-config model)))
  (for/list ([output (in-list (if trees-of-vectors? '(value margin leaf) every-output))])
    (predict model dm #:output output)))
