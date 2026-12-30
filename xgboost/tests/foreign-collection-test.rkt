#lang racket/base

;; The collector moves the memory of a vector, also one of several megabytes.
;; These tests pass fresh vectors to native code while it collects as often as
;; it can, and compare every result with one from a quiet collector.

(module+ test
  ;; test-runtime first: it pins OpenMP before the FFI loads.
  (require "../private/test-runtime.rkt" ;; noqa
           (only-in ffi/unsafe
                    -> _?
                    _float _fun _gcpointer _int _pointer _size _uint32 _uint64 _uintptr
                    cast get-ffi-obj make-ctype malloc memcpy ptr-add ptr-equal? ptr-ref
                    void/reference-sink)
           (only-in ffi/unsafe/vm vm-eval)
           ffi/vector
           (only-in racket/list range)
           (only-in racket/match match-lambda)
           rackunit
           syntax/parse/define
           "../foreign.rkt"
           (only-in "../foreign/array-interface.rkt" f32-column-table)
           (only-in "../foreign/dmatrix/create.rkt"
                    quantile-dmatrix-create-from-columns
                    quantile-dmatrix-create-from-csc
                    quantile-dmatrix-create-from-csr
                    quantile-dmatrix-create-from-mat)
           (only-in "../foreign/pointer.rkt" current-pointer-window-hook)
           (only-in "../foreign/raw.rkt" xgb-dmatrix-get-data-as-csr/raw)
           (only-in "../foreign/raw/booster.rkt" _Booster)
           (only-in "../foreign/raw/library.rkt" define-xgb)
           (only-in "../main.rkt"
                    columns->dmatrix
                    columns->quantile-dmatrix
                    csc->quantile-dmatrix
                    csr->quantile-dmatrix
                    inplace-predict-columns
                    quantile-dmatrix)
           (only-in "fixtures.rkt" prediction-as))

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

  (define-syntax-parse-rule (define-copy copy:id make:id length:id ->cpointer:id _element:id) ;; noqa
    (define (copy v) ;; noqa
      (define n (length v))
      (define new (make n))
      (memcpy (->cpointer new) (->cpointer v) n _element)
      new))

  (define-copy copy-f32 make-f32vector f32vector-length f32vector->cpointer _float)
  (define-copy copy-u32 make-u32vector u32vector-length u32vector->cpointer _uint32)
  (define-copy copy-u64 make-u64vector u64vector-length u64vector->cpointer _uint64)

  (define (f32-bytes v)
    (define bs (make-bytes (* 4 (f32vector-length v))))
    (memcpy bs (f32vector->cpointer v) (bytes-length bs))
    bs)

  (define (address v)
    (define ->cpointer
      (cond
        [(f32vector? v) f32vector->cpointer]
        [(u32vector? v) u32vector->cpointer]
        [else u64vector->cpointer]))
    (cast (->cpointer v) _pointer _uintptr))

  ;; The columns of a column-major matrix, in fresh vectors.
  (define (split-columns cells nrow)
    (for/list ([start (in-range 0 (f32vector-length cells) nrow)])
      (define column (make-f32vector nrow))
      (memcpy (f32vector->cpointer column) 0 (f32vector->cpointer cells) start nrow _float)
      column))

  (define (contents dm)
    (define n (dmatrix-num-non-missing dm))
    (define indptr (make-u64vector (add1 (dmatrix-nrow dm))))
    (define indices (make-u32vector n))
    (define data (make-f32vector n))
    (check-equal? (xgb-dmatrix-get-data-as-csr/raw dm "{}" indptr indices data) 0)
    (define bs (make-bytes (* 4 n)))
    (memcpy bs (u32vector->cpointer indices) (bytes-length bs))
    (list (dmatrix-ncol dm) bs (f32-bytes data)))

  ;; The bins and the entries, which are the lower edges of the bins.
  (define (bins dm)
    (define-values (starts cuts) (dmatrix-get-quantile-cut dm))
    (list (contents dm) (f32-bytes cuts) (u64vector->list starts)))

  ;; At least `times` rounds, and more until a vector has moved.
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
      (booster-set-params!
       b
       `(("max_depth" . "4") ("nthread" . "2") ("verbosity" . "0")
         ("num_class" . ,(number->string (if (= outputs 1) 0 outputs)))
         ("objective" . ,(if (= outputs 1) "reg:squarederror" "multi:softprob"))))
      (booster-update-one-iter! b 0 dm)
      (values b dm))
    (define-values (b _dm) (make-booster))
    (define (make-bins create . arguments)
      (define (set-labels! dm)
        (dmatrix-set-float-info! dm "label" (copy-f32 labels)))
      (bins (keyword-apply create
                           '(#:max-bin #:missing #:nthread #:ref #:who)
                           (list 64 +nan.0 #f #f 'test)
                           (append arguments (list set-labels!)))))
    (define calls
      (hash
       "in-place dense"
       (lambda ()
         (prediction-as f32-bytes
                        (booster-predict-from-dense b (copy-f32 cells) nrow 2)))
       "in-place dense with a margin"
       (lambda ()
         (prediction-as f32-bytes
                        (booster-predict-from-dense b (copy-f32 cells) nrow 2
                                                    #:base-margin (copy-f32 margin))))
       "in-place CSR"
       (lambda ()
         (prediction-as f32-bytes
                        (booster-predict-from-csr b (copy-u64 row-starts) (copy-u32 column-of)
                                                  (copy-f32 cells) 2)))
       "in-place CSR with a margin"
       (lambda ()
         (prediction-as f32-bytes
                        (booster-predict-from-csr b (copy-u64 row-starts) (copy-u32 column-of)
                                                  (copy-f32 cells) 2
                                                  #:base-margin (copy-f32 margin))))
       "in-place columnar with a margin"
       (lambda ()
         (prediction-as f32-bytes
                        (booster-predict-from-columnar b (split-columns by-column nrow)
                                                       #:base-margin (copy-f32 margin))))
       "a DMatrix from columns"
       (lambda ()
         (contents (dmatrix-create-from-columnar (split-columns by-column nrow))))
       "a DMatrix from CSR"
       (lambda ()
         (contents (dmatrix-create-from-csr (copy-u64 row-starts) (copy-u32 column-of)
                                            (copy-f32 cells) 2)))
       "a DMatrix from CSC"
       (lambda ()
         (contents (dmatrix-create-from-csc (copy-u64 column-starts) (copy-u32 row-of)
                                            (copy-f32 by-column) nrow)))
       "a quantile DMatrix from rows"
       (lambda ()
         (make-bins quantile-dmatrix-create-from-mat (copy-f32 cells) nrow 2))
       "a quantile DMatrix from CSR"
       (lambda ()
         (make-bins quantile-dmatrix-create-from-csr (copy-u64 row-starts) (copy-u32 column-of)
                    (copy-f32 cells) 2))
       "a quantile DMatrix from CSC"
       (lambda ()
         (make-bins quantile-dmatrix-create-from-csc (copy-u64 column-starts) (copy-u32 row-of)
                    (copy-f32 by-column) nrow))
       "a quantile DMatrix from columns"
       (lambda ()
         (make-bins quantile-dmatrix-create-from-columns (split-columns by-column nrow)))
       "custom gradients"
       (lambda ()
         (define-values (fresh dm) (make-booster))
         (booster-train-one-iter! fresh 1 dm (copy-f32 margin) (copy-f32 hessian))
         (prediction-as f32-bytes (booster-predict fresh dm #:output 'margin)))))

    (define expected
      (for/hash ([(name call) (in-hash calls)])
        (values name (call))))
    (define moves 0)
    (call-with-busy-collector
     trip-bytes
     (lambda ()
       (for* ([round (in-range (* 20 times))]
              #:break (and (>= round times) (positive? moves))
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
  (define _table-moved (vector-moved-before-call values))

  (define-xgb predict-moved-csr
    (_fun _Booster
          (_int = 0)
          (_uint64 = 0)
          (_uint64 = 0)
          (indptr : _u64-moved)
          (_uint64 = (u64vector-length indptr))
          _u32-moved
          (data : _f32-moved)
          (_uint64 = (f32vector-length data))
          (_uint64 = 2)
          (_float = +nan.0)
          (margin : _f32-moved)
          (_uint64 = (f32vector-length margin))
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
          (check-true (equal? (f32-bytes out) (f32-bytes expected)))))))

  (define-xgb predict-moved-columns
    (_fun _Booster
          (_int = 0)
          (_uint64 = 0)
          (_uint64 = 0)
          _table-moved
          (_uint64 = 2)
          (nrow : _uint64)
          (_float = +nan.0)
          (_pointer = #f)
          (_uint64 = 0)
          (_uint64 = nrow)
          (out : _f32vector)
          (_u64vector o 4)
          (_u64vector o 1)
          -> _int)
    #:c-id xgb_booster_predict_from_columns)

  ;; Two columns, column-major, and a booster that has trained on them.
  (define (column-data nrow)
    (define cells (make-f32vector (* 2 nrow)))
    (define labels (make-f32vector nrow))
    (for ([r (in-range nrow)])
      (f32vector-set! labels r (exact->inexact (modulo r 3)))
      (f32vector-set! cells r (exact->inexact (modulo r 3)))
      (f32vector-set! cells (+ nrow r) (exact->inexact (modulo r 4))))
    (define dm (dmatrix-create-from-columnar (split-columns cells nrow)))
    (dmatrix-set-float-info! dm "label" labels)
    (define b (booster-create (list dm)))
    (booster-update-one-iter! b 0 dm)
    (values cells b dm))

  (for ([nrow (in-list '(300 530000))])
    (define-values (cells b dm) (column-data nrow))
    (define expected (prediction-as f32-bytes (booster-predict b dm)))

    (test-case (format "columns of ~a rows and their table that move reach the call" nrow)
      (define out (make-f32vector nrow))
      (define-values (columns old-addresses status)
        (call-with-trip-bytes
         trip-bytes/large
         (lambda ()
           (define columns (split-columns cells nrow))
           (define table (f32-column-table columns))
           (define old-addresses (map address columns))
           (set! moving table)
           (values columns old-addresses (predict-moved-columns b table nrow out)))))
      (check-equal? status 0)
      (check-true moved?)
      (check-false (ormap = old-addresses (map address columns)))
      (check-true (equal? (f32-bytes out) (car expected))))

    (test-case (format "the table of columns of ~a rows has the columns themselves" nrow)
      ;; No collection may come between the reads of the two addresses.
      (call-with-trip-bytes
       trip-bytes/large
       (lambda ()
         (define columns (split-columns cells nrow))
         (define table (f32-column-table columns))
         (for ([(column i) (in-indexed columns)])
           (check-true (ptr-equal? (ptr-ref table _gcpointer i) (f32vector->cpointer column))
                       (format "column ~a is a copy" i))))))

    ;; `call` takes the vectors that `make` gives, in the forms of the public functions.
    (define nonzero-starts (list->u64vector (range 0 (add1 (* 2 nrow)) 2)))
    (define column-of (list->u32vector (for*/list ([_ (in-range nrow)] [c (in-range 2)]) c)))
    (define row-of (list->u32vector (for*/list ([_ (in-range 2)] [r (in-range nrow)]) r)))
    (define by-row (make-f32vector (* 2 nrow)))
    (for* ([r (in-range nrow)] [c (in-range 2)])
      (f32vector-set! by-row (+ (* 2 r) c) (f32vector-ref cells (+ (* c nrow) r))))
    (define (make-columns)
      (split-columns cells nrow))
    (define expected-bins
      (bins (columns->quantile-dmatrix (make-columns))))
    (define (check-moved name make call result)
      (test-case (format "~a gives the same for ~a rows that move before the call" name nrow)
        (define moves 0)
        (call-with-trip-bytes
         trip-bytes/large
         (lambda ()
           (define vectors (make))
           (define old-addresses (map address vectors))
           (define (move!)
             (collect-garbage 'minor)
             (unless (ormap = old-addresses (map address vectors))
               (set! moves (add1 moves))))
           (check-true (equal? (parameterize ([current-pointer-window-hook move!])
                                 (call vectors))
                               result))))
        (check-true (positive? moves) "no vector moved")))

    (check-moved "columns->dmatrix" make-columns
                 (lambda (columns) (contents (columns->dmatrix columns)))
                 (contents dm))
    (check-moved "inplace-predict-columns" make-columns
                 (lambda (columns) (f32-bytes (inplace-predict-columns b columns #:as 'f32vector)))
                 (car expected))
    (check-moved "columns->quantile-dmatrix" make-columns
                 (lambda (columns) (bins (columns->quantile-dmatrix columns)))
                 expected-bins)
    (check-moved "quantile-dmatrix"
                 (lambda () (list (copy-f32 by-row)))
                 (match-lambda [(list values) (bins (quantile-dmatrix values #:ncol 2))])
                 expected-bins)
    (check-moved "csr->quantile-dmatrix"
                 (lambda () (list (copy-u64 nonzero-starts) (copy-u32 column-of) (copy-f32 by-row)))
                 (match-lambda [(list indptr indices values)
                                (bins (csr->quantile-dmatrix indptr indices values 2))])
                 expected-bins)
    (check-moved "csc->quantile-dmatrix"
                 (lambda ()
                   (list (u64vector 0 nrow (* 2 nrow)) (copy-u32 row-of) (copy-f32 cells)))
                 (match-lambda [(list indptr indices values)
                                (bins (csc->quantile-dmatrix indptr indices values nrow))])
                 expected-bins))

  ;; C gives the address inside a block, and Racket a pointer with an offset.
  (define view-from-c
    (get-ffi-obj "memmove" #f (_fun (p : _pointer) (_pointer = p) (_size = 0) (n : _?)
                                    -> (_f32vector o n))))

  (define (view-with-offset pointer n)
    (s:f32vector pointer n))

  (for ([(kind mode view) (in-parallel '("an address from C" "an offset")
                                       '(atomic-interior atomic)
                                       (list view-from-c view-with-offset))])
    (test-case (format "columns that are parts of one block, by ~a, survive collections" kind)
      (define nrow 100)
      (define-values (cells _b whole) (column-data nrow))
      (define expected (contents whole))
      (for ([_ (in-range 20)])
        (define block (malloc (* 3 nrow) _float mode))
        (memcpy block nrow (f32vector->cpointer cells) (* 2 nrow) _float)
        (define (column i)
          (view (ptr-add block (* i nrow) _float) nrow))
        (define columns (list (column 1) (column 2)))
        (define dm
          (parameterize ([current-pointer-window-hook (lambda () (collect-garbage 'minor))])
            (columns->dmatrix columns)))
        (check-equal? (contents dm) expected)
        (void/reference-sink block))
      (collect-garbage))))
