#lang racket/base

;; The collector moves the memory of a vector, also one of several megabytes.
;; These tests pass fresh vectors to native code while it collects as often as
;; it can, and compare every result with one from a quiet collector.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/unsafe
                    -> _float _fun _int _pointer _string/utf-8 _uint32 _uint64 _uintptr
                    cast make-ctype memcpy void/reference-sink)
           (only-in ffi/unsafe/vm vm-eval)
           ffi/vector
           rackunit
           syntax/parse/define
           "../foreign.rkt"
           (only-in "../foreign/raw.rkt" xgb-dmatrix-get-data-as-csr/raw)
           (only-in "../foreign/raw/booster.rkt" _Booster)
           (only-in "../foreign/raw/library.rkt" define-xgb))

  ;; A block of 2 MiB or more moves only at its first collection, which its own
  ;; allocation triggers unless `trip-bytes` is this large.
  (define trip-bytes/large (expt 2 29))

  (define (call-with-trip-bytes trip-bytes thunk)
    (define usual-trip-bytes (vm-eval '(collect-trip-bytes)))
    (dynamic-wind (lambda () (vm-eval `(collect-trip-bytes ,trip-bytes)))
                  thunk
                  (lambda () (vm-eval `(collect-trip-bytes ,usual-trip-bytes)))))

  ;; Collections come after every `trip-bytes` allocated, wherever interrupts are
  ;; enabled, and from another thread.
  (define (call-with-busy-collector trip-bytes thunk)
    (define collector
      (thread (lambda ()
                (for ([i (in-naturals)])
                  (collect-garbage (if (zero? (modulo i 20)) 'major 'minor))
                  (make-f32vector 10000 -7.0)
                  (sleep 0)))))
    (call-with-trip-bytes trip-bytes thunk)
    (kill-thread collector))

  (define (copy-f32 v)
    (define new (make-f32vector (f32vector-length v)))
    (memcpy (f32vector->cpointer new) (f32vector->cpointer v) (f32vector-length v) _float)
    new)

  (define (copy-u32 v)
    (define new (make-u32vector (u32vector-length v)))
    (memcpy (u32vector->cpointer new) (u32vector->cpointer v) (u32vector-length v) _uint32)
    new)

  (define (copy-u64 v)
    (define new (make-u64vector (u64vector-length v)))
    (memcpy (u64vector->cpointer new) (u64vector->cpointer v) (u64vector-length v) _uint64)
    new)

  (define (f32-bytes v)
    (define bs (make-bytes (* 4 (f32vector-length v))))
    (memcpy bs (f32vector->cpointer v) (bytes-length bs))
    bs)

  (define (address v)
    (cast (f32vector->cpointer v) _pointer _uintptr))

  (define (contents dm)
    (define n (dmatrix-num-non-missing dm))
    (define indptr (make-u64vector (add1 (dmatrix-nrow dm))))
    (define indices (make-u32vector n))
    (define data (make-f32vector n))
    (check-equal? (xgb-dmatrix-get-data-as-csr/raw dm "{}" indptr indices data) 0)
    (define bs (make-bytes (* 4 n)))
    (memcpy bs (u32vector->cpointer indices) (bytes-length bs))
    (list (dmatrix-ncol dm) bs (f32-bytes data)))

  ;; `outputs` margins and gradients for each of `nrow` rows of 2 features.
  (define (check-everything #:rows nrow #:outputs outputs #:times times #:trip-bytes trip-bytes)
    (define entries (* 2 nrow))
    (define cells (make-f32vector entries))
    (define by-column (make-f32vector entries))
    (define column-of (make-u32vector entries))
    (define row-of (make-u32vector entries))
    (define row-starts (make-u64vector (add1 nrow)))
    (define column-starts (u64vector 0 nrow entries))
    (define labels (make-f32vector nrow))
    (for ([r (in-range nrow)])
      (u64vector-set! row-starts (add1 r) (* 2 (add1 r)))
      (f32vector-set! labels r (exact->inexact (modulo r (max 2 outputs))))
      (for ([c (in-range 2)])
        (define cell (exact->inexact (modulo (* (+ r 1) (+ c 7)) 61)))
        (f32vector-set! cells (+ (* 2 r) c) cell)
        (f32vector-set! by-column (+ (* nrow c) r) cell)
        (u32vector-set! column-of (+ (* 2 r) c) c)
        (u32vector-set! row-of (+ (* nrow c) r) r)))
    (u64vector-set! row-starts 0 0)
    (define margin (make-f32vector (* outputs nrow)))
    (define hessian (make-f32vector (* outputs nrow) 1.0))
    (for ([i (in-range (* outputs nrow))])
      (f32vector-set! margin i (/ (exact->inexact (modulo i 37)) 16.0)))

    (define (make-booster)
      (define dm (dmatrix-create-from-mat cells nrow 2))
      (dmatrix-set-float-info! dm "label" labels)
      (define b (booster-create (list dm)))
      (for ([param (in-list `(("max_depth" "4") ("nthread" "2") ("verbosity" "0")
                              ("num_class" ,(number->string (if (= outputs 1) 0 outputs)))
                              ("objective" ,(if (= outputs 1)
                                                "reg:squarederror"
                                                "multi:softprob"))))])
        (apply booster-set-param! b param))
      (booster-update-one-iter! b 0 dm)
      (values b dm))
    (define-values (b _dm) (make-booster))
    (define-syntax-parse-rule (prediction call:expr) ;; noqa
      (let-values ([(predictions shape) call])
        (list (f32-bytes predictions) shape)))

    (define calls
      (hash
       "in-place dense"
       (lambda ()
         (prediction (booster-predict-from-dense b (copy-f32 cells) nrow 2)))
       "in-place dense with a margin"
       (lambda ()
         (prediction (booster-predict-from-dense b (copy-f32 cells) nrow 2
                                                 #:base-margin (copy-f32 margin))))
       "in-place CSR"
       (lambda ()
         (prediction (booster-predict-from-csr b (copy-u64 row-starts) (copy-u32 column-of)
                                               (copy-f32 cells) 2)))
       "in-place CSR with a margin"
       (lambda ()
         (prediction (booster-predict-from-csr b (copy-u64 row-starts) (copy-u32 column-of)
                                               (copy-f32 cells) 2
                                               #:base-margin (copy-f32 margin))))
       "in-place columnar with a margin"
       (lambda ()
         (define left (make-f32vector nrow))
         (define right (make-f32vector nrow))
         (memcpy (f32vector->cpointer left) (f32vector->cpointer by-column) nrow _float)
         (memcpy (f32vector->cpointer right) 0 (f32vector->cpointer by-column) nrow nrow _float)
         (prediction (booster-predict-from-columnar b (list left right)
                                                    #:base-margin (copy-f32 margin))))
       "a DMatrix from CSR"
       (lambda ()
         (contents (dmatrix-create-from-csr (copy-u64 row-starts) (copy-u32 column-of)
                                            (copy-f32 cells) 2)))
       "a DMatrix from CSC"
       (lambda ()
         (contents (dmatrix-create-from-csc (copy-u64 column-starts) (copy-u32 row-of)
                                            (copy-f32 by-column) nrow)))
       "custom gradients"
       (lambda ()
         (define-values (fresh dm) (make-booster))
         (booster-train-one-iter! fresh 1 dm (copy-f32 margin) (copy-f32 hessian))
         (prediction (booster-predict fresh dm #:output 'margin)))))

    (define expected
      (for/hash ([(name call) (in-hash calls)])
        (values name (call))))
    (define moves 0)
    (call-with-busy-collector
     trip-bytes
     (lambda ()
       (for* ([_ (in-range times)]
              [(name call) (in-hash calls)])
         (define witness (make-f32vector entries))
         (define old-address (address witness))
         (define got (call))
         (unless (= (address witness) old-address)
           (set! moves (add1 moves)))
         (void/reference-sink witness)
         (check-true (equal? got (hash-ref expected name)) name))))
    (check-true (positive? moves) "no vector moved"))

  (test-case "vectors of a few KiB move while native calls take them"
    (check-everything #:rows 300 #:outputs 1 #:times 60 #:trip-bytes 4096)
    (check-everything #:rows 300 #:outputs 3 #:times 60 #:trip-bytes 4096))

  (test-case "vectors of more than 2 MiB move while native calls take them"
    (check-everything #:rows 530000 #:outputs 1 #:times 3 #:trip-bytes trip-bytes/large)
    (check-everything #:rows 530000 #:outputs 3 #:times 2 #:trip-bytes trip-bytes/large))

  ;; Collects between the conversion of `moving` and the call.
  (define moving #f)
  (define moved? #f)
  (define (vector-moved-before-call ->cpointer)
    (make-ctype _pointer
                (lambda (v)
                  (define (current-address) (cast (->cpointer v) _pointer _uintptr))
                  (define pointer (->cpointer v))
                  (define old-address (current-address))
                  (when (eq? v moving)
                    (collect-garbage 'minor)
                    (set! moved? (not (= (current-address) old-address))))
                  pointer)
                #f))
  (define _f32-moved (vector-moved-before-call f32vector->cpointer))
  (define _u32-moved (vector-moved-before-call u32vector->cpointer))
  (define _u64-moved (vector-moved-before-call u64vector->cpointer))

  (define-xgb predict-moved-csr
    (_fun _Booster
          (indptr : _u64-moved)
          (_uint64 = (u64vector-length indptr))
          _u32-moved
          (data : _f32-moved)
          (_uint64 = (f32vector-length data))
          (_uint64 = 2)
          (margin : _f32-moved)
          (_uint64 = (f32vector-length margin))
          (_string/utf-8 = (string-append "{\"type\":0,\"training\":false,\"iteration_begin\":0,"
                                          "\"iteration_end\":0,\"strict_shape\":false,"
                                          "\"missing\":NaN}"))
          (_uint64 = (f32vector-length out))
          (out : _f32vector)
          (_u64vector o 4)
          (_u64vector o 1)
          -> _int)
    #:c-id xgb_booster_predict_from_csr)

  (for ([nrow (in-list '(300 530000))])
    (test-case (format "vectors of ~a rows that move after their conversion reach the call" nrow)
      (define labels (make-f32vector nrow))
      (define indptr (make-u64vector (add1 nrow)))
      (define indices (make-u32vector (* 2 nrow)))
      (define data (make-f32vector (* 2 nrow)))
      (define margin (make-f32vector nrow))
      (u64vector-set! indptr 0 0)
      (for ([r (in-range nrow)])
        (f32vector-set! labels r (exact->inexact (modulo r 3)))
        (f32vector-set! margin r (exact->inexact (modulo r 5)))
        (u64vector-set! indptr (add1 r) (* 2 (add1 r)))
        (for ([c (in-range 2)])
          (u32vector-set! indices (+ (* 2 r) c) c)
          (f32vector-set! data (+ (* 2 r) c) (exact->inexact (modulo r (+ 3 c))))))
      (define dm (dmatrix-create-from-mat data nrow 2))
      (dmatrix-set-float-info! dm "label" labels)
      (define b (booster-create (list dm)))
      (booster-update-one-iter! b 0 dm)
      (define-values (expected _shape)
        (booster-predict-from-csr b indptr indices data 2 #:base-margin margin))
      (for ([position (in-range 4)])
        (define out (make-f32vector nrow))
        (define status
          (call-with-trip-bytes
           trip-bytes/large
           (lambda ()
             (define inputs
               (list (copy-u64 indptr) (copy-u32 indices) (copy-f32 data) (copy-f32 margin)))
             (set! moving (list-ref inputs position))
             (apply predict-moved-csr b (append inputs (list out))))))
        (with-check-info (['position position])
          (check-equal? status 0)
          (check-true moved?)
          (check-true (equal? (f32-bytes out) (f32-bytes expected))))))))
