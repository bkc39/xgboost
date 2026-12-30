#lang racket/base

;; The input reaches XGBoost without a copy, so the peak memory of a call has none.
;; Each peak is of a process of its own.

(module+ test
  (require (only-in compiler/find-exe find-exe)
           (only-in racket/match match match-define)
           (only-in racket/port with-output-to-string)
           racket/runtime-path
           (only-in racket/system system*)
           rackunit
           (only-in "fixtures.rkt" call-with-temporary-directory process-memory write-program!))

  (define-runtime-path main "../main.rkt")
  (define-runtime-path foreign "../foreign.rkt")
  (define-runtime-path fixtures "fixtures.rkt")

  (define nrow 500000)
  (define ncol 50)
  (define input-kib (/ (* 4 nrow ncol) 1024))

  (define clear-refs "/proc/self/clear_refs")

  (define (in-file path)
    `(file ,(path->string path)))

  ;; "5" sets VmHWM, the peak, to the memory in use. Racket keeps the memory that a
  ;; collection frees, and a copy would fit in it, so the program gives it back first.
  (define (program data action)
    `((require ffi/unsafe
               ffi/unsafe/vm
               ffi/vector
               ,(in-file main)
               (prefix-in foreign: ,(in-file foreign))
               (only-in ,(in-file fixtures) process-memory)
               (only-in racket/file display-to-file))
      (define one-column (make-f32vector ,nrow))
      (for ([i (in-range ,nrow)])
        (f32vector-set! one-column i (exact->inexact (modulo (* i 7919) 1009))))
      (define (repeated n) ;; noqa
        (define v (make-f32vector (* n ,nrow)))
        (for ([i (in-range n)])
          (memcpy (f32vector->cpointer v) (* i ,nrow) (f32vector->cpointer one-column) ,nrow _float))
        v)
      (define model ;; noqa
        (train (dmatrix (for/list ([r (in-range 20)])
                          (for/list ([c (in-range ,ncol)]) (modulo (* r (add1 c)) 13)))
                        #:labels (for/list ([r (in-range 20)]) r))
               #:rounds 2 #:params '((verbosity . 0))))
      (define input ,data)
      (vm-eval '(heap-reserve-ratio 0.0))
      (for ([_ (in-range 3)]) (collect-garbage))
      (display-to-file 5 ,clear-refs #:exists 'append)
      (define memory (process-memory "VmRSS:"))
      (define swap (process-memory "VmSwap:"))
      (define result ,action)
      (define peak (process-memory "VmHWM:"))
      (write (list (- peak memory) (- (process-memory "VmSwap:") swap)))
      (void/reference-sink input result)))

  ;; -> KiB, or #f if the system swapped, which hides memory.
  (define (growth data action)
    (define output
      (call-with-temporary-directory
       (lambda (dir)
         (define file (build-path dir "peak.rkt"))
         (apply write-program! file (program data action))
         (with-output-to-string
          (lambda ()
            (parameterize ([current-environment-variables
                            (environment-variables-copy (current-environment-variables))])
              (putenv "OMP_NUM_THREADS" "2")
              (check-true (system* (find-exe) file) (format "~s" action))))))))
    (match-define (list peak swapped) (read (open-input-string output)))
    (and (zero? swapped) peak))

  (define rows `(repeated ,ncol))
  (define columns `(for/list ([_ (in-range ,ncol)]) (repeated 1)))

  (define (check-below-half extra)
    (check < extra (/ input-kib 2)))

  (define measurable?
    (and (process-memory "VmHWM:") (process-memory "VmSwap:") (file-exists? clear-refs)))

  (when measurable?
    (define from-rows (growth rows `(dmatrix input #:ncol ,ncol)))

    (for ([(name data action)
           (in-parallel
            '("columns->dmatrix" "dmatrix-create-from-dense")
            (list columns rows)
            `((columns->dmatrix input) (foreign:dmatrix-create-from-dense input ,nrow ,ncol)))])
      (test-case (format "~a takes no more memory than dmatrix" name)
        (define peak (growth data action))
        (when (and from-rows peak)
          (check-below-half (- peak from-rows)))))

    (test-case "columns->quantile-dmatrix takes no more memory than quantile-dmatrix"
      (define rows-peak (growth rows `(quantile-dmatrix input #:ncol ,ncol)))
      (define columns-peak (growth columns '(columns->quantile-dmatrix input)))
      (when (and rows-peak columns-peak)
        (check-below-half (- columns-peak rows-peak))))

    (test-case "a quantile DMatrix and its training take less than half the memory of a dmatrix"
      (define (training constructor)
        `(let ([dm (,constructor input #:ncol ,ncol #:labels one-column)])
           (list dm (train dm #:rounds 5 #:params '((verbosity . 0))))))
      (define plain (growth rows (training 'dmatrix)))
      (define quantile (growth rows (training 'quantile-dmatrix)))
      (when (and plain quantile)
        (check < quantile (/ plain 2))))

    (test-case "a fit takes less than half the memory of one on the values"
      (define (fit params)
        `(xgb-regressor-fit input one-column
                            #:ncol ,ncol
                            #:n-estimators 5
                            #:params '((verbosity . 0) ,@params)))
      (define on-bins (growth rows (fit '())))
      (define on-values (growth rows (fit '((sparse_threshold . 0.2)))))
      (when (and on-bins on-values)
        (check < on-bins (/ on-values 2))))

    (test-case "inplace-predict-columns does not copy the columns"
      (match (growth columns '(inplace-predict-columns model input #:as 'f32vector))
        [#f (void)]
        [peak (check-below-half peak)]))))
