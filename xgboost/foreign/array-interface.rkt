#lang racket/base

;; JSON array-interface builders and parsers.
;;
;; XGBoost's modern data-ingest APIs take buffers described by a JSON
;; "__array_interface__" string: a raw pointer integer, a typestr, and a
;; shape.  These helpers encode Racket f32/u32/u64 vectors into that form
;; and decode the JSON XGBoost hands back.

(require ffi/unsafe
         ffi/vector
         json
         racket/string
         syntax/parse/define)

(provide json-number
         missing-config
         dims->json
         array-interface-json
         f32-array-interface
         u64-array-interface
         u32-array-interface
         columnar-array-interface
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
  (format "{\"missing\":~a}" (json-number missing)))

(define (dims->json dims)
  (string-join (map number->string dims) ","))

(define (array-interface-json ptr typestr dims)
  (format "{\"data\":[~a,false],\"typestr\":\"~a\",\"shape\":[~a],\"version\":3}"
          (cast ptr _pointer _uintptr)
          typestr
          (dims->json dims)))

;; The collector cannot see an address printed into a string, and it moves
;; ffi/vector storage.  Each builder therefore copies its vector into
;; non-moving memory that lives as long as the returned JSON string does.
(define pinned-buffers (make-ephemeron-hasheq))

(define (pinned-array-interface src nbytes typestr dims)
  (define buf (malloc (max 1 nbytes) 'atomic-interior))
  (memcpy buf src nbytes)
  (define json (array-interface-json buf typestr dims))
  (hash-set! pinned-buffers json buf)
  json)

(define (f32-array-interface vec dims)
  (pinned-array-interface (f32vector->cpointer vec)
                          (* 4 (f32vector-length vec))
                          "<f4" dims))

(define (u64-array-interface vec)
  (pinned-array-interface (u64vector->cpointer vec)
                          (* 8 (u64vector-length vec))
                          "<u8" (list (u64vector-length vec))))

(define (u32-array-interface vec)
  (pinned-array-interface (u32vector->cpointer vec)
                          (* 4 (u32vector-length vec))
                          "<u4" (list (u32vector-length vec))))

(define (columnar-array-interface columns nrow)
  (define parts
    (for/list ([col (in-list columns)])
      (f32-array-interface col (list nrow))))
  (define json (format "[~a]" (string-join parts ",")))
  (hash-set! pinned-buffers json parts)
  json)

;; Binds each name to an array-interface string and keeps it, and so its
;; pinned buffer, reachable until the body (the native call) has returned.
(define-syntax-parse-rule (with-array-interfaces ([name:id json:expr] ...)
                            body:expr ...+)
  (let ([name json] ...)
    (begin0 (let () body ...)
            (void/reference-sink name ...))))

(define (typestr-size typestr)
  (string->number (substring typestr 2)))

(define (contiguous-strides shape itemsize)
  (for/foldr ([strides '()] [step itemsize] #:result strides)
             ([d (in-list shape)])
    (values (cons step strides) (* step d))))

(define (parse-array-interface who s expected-typestr)
  (define j (string->jsexpr s))
  (define (malformed field)
    (raise-arguments-error who "malformed array interface"
                           "field" field
                           "interface" s))
  (unless (hash? j) (malformed "<top level>"))
  (define data (hash-ref j 'data #f))
  (define typestr (hash-ref j 'typestr #f))
  (define shape (hash-ref j 'shape #f))
  (unless (and (pair? data) (exact-nonnegative-integer? (car data)))
    (malformed "data"))
  (unless (equal? typestr expected-typestr)
    (error who "expected typestr ~s, got ~s" expected-typestr typestr))
  (unless (and (list? shape) (andmap exact-nonnegative-integer? shape))
    (malformed "shape"))
  (define strides (hash-ref j 'strides (json-null)))
  (unless (or (eq? strides (json-null))
              (equal? strides (contiguous-strides shape (typestr-size typestr))))
    (malformed "strides"))
  (define n (apply * shape))
  (when (and (positive? n) (zero? (car data)))
    (malformed "data"))
  (values (cast (car data) _uintptr _pointer) n))

(define (array-interface->u64vector s)
  (define-values (ptr n) (parse-array-interface 'array-interface->u64vector s "<u8"))
  (define vec (make-u64vector n))
  (memcpy (u64vector->cpointer vec) ptr (* n 8))
  vec)

(define (array-interface->f32vector s)
  (define-values (ptr n) (parse-array-interface 'array-interface->f32vector s "<f4"))
  (define vec (make-f32vector n))
  (memcpy (f32vector->cpointer vec) ptr (* n 4))
  vec)
