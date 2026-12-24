#lang scribble/lp2

@(require (for-label (only-in datasets/core dataset-table)
                     ffi/vector
                     racket/base
                     racket/file
                     xgboost))

@section[#:tag "ex-dmatrix-constructors"]{DMatrix constructors}

@racket[dmatrix] reads rows, tables, Polars DataFrames and flat vectors. Other
constructors read the common sparse and external layouts: CSR (@racket[csr->dmatrix]), CSC
(@racket[csc->dmatrix]), columnar struct-of-arrays
(@racket[columns->dmatrix]), and libsvm/CSV files
(@racket[uri->dmatrix]). This example builds the same little @tt{2×3}
matrix eight different ways and reads each back with @racket[dmatrix->list].

@chunk[<r12-require>
(require (only-in datasets/core dataset-table)
         ffi/vector
         (only-in polars dataframe series)
         racket/file
         xgboost)]

@chunk[<r12-provide>
(provide run-example)]

@bold{Helpers.} A per-matrix summary, and a libsvm file written to a temp path
then loaded by URI:

@chunk[<r12-helpers>
  (define (matrix-summary dm)
    (hash 'rows (dmatrix-rows dm) 'cols (dmatrix-cols dm)
          'names (dmatrix-feature-names dm)
          'values (dmatrix->list dm)))
  (define (make-libsvm-dmatrix)
    (define tmp (make-temporary-file "xgboost-e2e-~a.libsvm"))
    (dynamic-wind
      void
      (lambda ()
        (call-with-output-file tmp
          (lambda (out)
            (displayln "0 0:1 1:2 2:3" out)
            (displayln "1 0:4 1:5 2:6" out))
          #:exists 'truncate)
        (uri->dmatrix tmp #:format "libsvm"))
      (lambda () (when (file-exists? tmp) (delete-file tmp)))))]

@bold{The run.} The CSR and CSC forms omit two entries, which read back as
@racket[+nan.0]; the others carry all six values. The table and the DataFrame name
their columns, which become the feature names.
@racket[run-example] returns a summary of each:

@chunk[<r12-run>
(define (run-example)
  (define rows (dmatrix '((1 2 3) (4 5 6))))
  (define table
    (dmatrix (dataset-table '("a" "b" "c") '((1 4) (2 5) (3 6)))))
  (define frame
    (dmatrix (dataframe (list (series '(1 4) #:name "a")
                              (series '(2 5) #:name "b")
                              (series '(3 6) #:name "c")))))
  (define dense
    (dmatrix (f32vector 1.0 2.0 3.0  4.0 5.0 6.0) #:ncol 3))
  (define csr
    (csr->dmatrix (u64vector 0 2 4) (u32vector 0 2 1 2)
                  (f32vector 1.0 3.0 5.0 6.0) 3))
  (define csc
    (csc->dmatrix (u64vector 0 1 2 4) (u32vector 0 1 0 1)
                  (f32vector 1.0 5.0 3.0 6.0) 2))
  (define columnar
    (columns->dmatrix
     (list (f32vector 1.0 4.0) (f32vector 2.0 5.0) (f32vector 3.0 6.0))))
  (hash 'rows (matrix-summary rows)
        'table (matrix-summary table)
        'frame (matrix-summary frame)
        'dense (matrix-summary dense)
        'csr (matrix-summary csr)
        'csc (matrix-summary csc)
        'columnar (matrix-summary columnar)
        'libsvm (matrix-summary (make-libsvm-dmatrix))))]

The harness @filepath{test/12-dmatrix-constructors.rkt} prints each matrix's
shape and asserts that each form without absent entries matches the full matrix,
while CSR and CSC reproduce the sparse one.

@chunk[<*>
  <r12-require>
  <r12-provide>
  <r12-helpers>
  <r12-run>]
