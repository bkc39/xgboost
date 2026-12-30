#lang racket/base

;; JSON array-interface builders and parsers, and the table of column addresses.
;;
;; XGBoost's modern data-ingest APIs take buffers described by a JSON
;; "__array_interface__" string: a raw pointer integer, a typestr, and a
;; shape.  These helpers encode Racket f32/u32 vectors into that form
;; and decode the JSON XGBoost hands back.

(require ffi/unsafe
         ffi/unsafe/alloc
         ffi/vector
         json
         (only-in racket/match match ==)
         racket/string
         syntax/parse/define
         "pointer.rkt")

(provide json-number
         missing-config
         dims->json
         array-interface-json
         f32-array-interface
         u32-array-interface
         f32-column-table
         pinned-buffer-count
         with-array-interfaces
         parse-array-interface
         array-interface->u64vector
         array-interface->f32vector)

(define (json-number v)
  (cond
    [(not (= v v)) "NaN"]
    [(eqv? v +inf.0) "Infinity"]
    [(eqv? v -inf.0) "-Infinity"]
    [else (number->string v)]))

(define (missing-config missing)
  (format "{\"missing\":~a}" (json-number (real->double-flonum missing))))

(define (dims->json dims)
  (string-join (map number->string dims) ","))

(define (array-interface-json ptr typestr dims)
  (format "{\"data\":[~a,false],\"typestr\":\"~a\",\"shape\":[~a],\"version\":3}"
          (cast ptr _pointer _uintptr)
          typestr
          (dims->json dims)))

;; A printed address must name memory that stays in place. ffi/vector storage can
;; move, and so does an 'atomic-interior block of 2 MB or more on Racket 9.0-9.3.
;; A buffer lives until its string is released or collected.
(define pinned-buffers (make-ephemeron-hasheq))
(define free-pinned! ((deallocator) free))
(define malloc-pinned ((allocator free-pinned!) (lambda (nbytes) (malloc nbytes 'raw))))

;; For tests; `hash-count` includes the keys of an ephemeron table that are gone.
(define (pinned-buffer-count)
  (length (hash-keys pinned-buffers)))

(define (release-array-interface! json)
  (match (hash-ref pinned-buffers json #f)
    [(? cpointer? buf) (free-pinned! buf)]
    [_ (void)])
  (hash-remove! pinned-buffers json))

(define (pinned-array-interface src nbytes typestr dims)
  (define buf (malloc-pinned (max 1 nbytes)))
  (memcpy buf src nbytes)
  (define json (array-interface-json buf typestr dims))
  (hash-set! pinned-buffers json buf)
  json)

(define (f32-array-interface vec dims)
  (pinned-array-interface (f32vector->cpointer vec)
                          (* 4 (f32vector-length vec))
                          "<f4" dims))

(define (u32-array-interface vec)
  (pinned-array-interface (u32vector->cpointer vec)
                          (* 4 (u32vector-length vec))
                          "<u4" (list (u32vector-length vec))))

;; The collector updates the addresses of its blocks in 'nonatomic memory, and keeps
;; the blocks. An address inside a block corrupts its heap. A vector has one if its
;; pointer has an offset, or came from C and so is not `cpointer-gcable?`: it is copied.
(define (f32-column-table columns)
  (define table (malloc (length columns) _gcpointer 'nonatomic))
  (for ([column (in-list columns)]
        [i (in-naturals)])
    (define pointer (f32vector->cpointer column))
    (define whole
      (if (and (cpointer-gcable? pointer) (zero? (ptr-offset pointer)))
          column
          (with-borrowed column ([(values-pointer) pointer])
            (cblock->f32vector values-pointer (f32vector-length column)))))
    (ptr-set! table _gcpointer i (f32vector->cpointer whole)))
  ((current-pointer-window-hook))
  table)

;; The buffers are freed on a normal return only: a log callback in `body` can
;; escape and come back, as a generator does.  An escape leaves them to the
;; collector, and `release-array-interface!` keeps the strings reachable.
(define-syntax-parse-rule (with-array-interfaces ([name:id json:expr] ...)
                            body:expr ...+)
  (let ([name json] ...)
    ((current-pointer-window-hook))
    (begin0 (let () body ...)
            (release-array-interface! name) ...)))

(define (typestr-size typestr)
  (string->number (substring typestr 2)))

(define (contiguous-strides shape itemsize)
  (for/foldr ([strides '()] [step itemsize] #:result strides)
             ([d (in-list shape)])
    (values (cons step strides) (* step d))))

(define (parse-array-interface who s expected-typestr)
  (define (malformed field)
    (raise-arguments-error who "malformed array interface"
                           "field" field
                           "interface" s))
  (match (string->jsexpr s)
    [(and j (hash-table ['data (cons (? exact-nonnegative-integer? addr) _)]
                        ['typestr (== expected-typestr)]
                        ['shape (list (? exact-nonnegative-integer? shape) ...)]))
     (define n (apply * shape))
     (define strides (hash-ref j 'strides (json-null)))
     (cond
       [(not (or (eq? strides (json-null))
                 (equal? strides (contiguous-strides
                                  shape (typestr-size expected-typestr)))))
        (malformed "strides")]
       [(and (positive? n) (zero? addr)) (malformed "data")]
       [else (values (cast addr _uintptr _pointer) n)])]
    [(hash-table ['typestr (? string? typestr)])
     #:when (not (equal? typestr expected-typestr))
     (error who "expected typestr ~s, got ~s" expected-typestr typestr)]
    [_ (malformed "data, typestr, or shape")]))

(define (array-interface->u64vector s)
  (define-values (ptr n) (parse-array-interface 'array-interface->u64vector s "<u8"))
  (cblock->u64vector ptr n))

(define (array-interface->f32vector s)
  (define-values (ptr n) (parse-array-interface 'array-interface->f32vector s "<f4"))
  (cblock->f32vector ptr n))
