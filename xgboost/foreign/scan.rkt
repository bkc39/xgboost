#lang racket/base

;; Finds an infinity by its bytes: much faster than by reading the elements.

(require (only-in ffi/unsafe _float memcpy)
         (only-in ffi/vector f32vector->cpointer f32vector-length)
         (only-in racket/fixnum fx+ fx- fx= fx>= fxand))

(provide f32vector-infinity-index)

(define chunk-elements 16384)

;; The bytes are little-endian, as in the array interface's "<f4"; `i` is an
;; element's last one. Most elements fail the first test.
(define (infinite-at? bytes i)
  (and (fx= (fxand (bytes-ref bytes i) #x7f) #x7f)
       (fx= (bytes-ref bytes (fx- i 1)) #x80)
       (fx= (bytes-ref bytes (fx- i 2)) 0)
       (fx= (bytes-ref bytes (fx- i 3)) 0)))

(define (f32vector-infinity-index v)
  (define n (f32vector-length v))
  (define chunk (make-bytes (* 4 (min n chunk-elements))))
  (for/or ([start (in-range 0 n chunk-elements)])
    (define count (min chunk-elements (- n start)))
    (memcpy chunk 0 (f32vector->cpointer v) start count _float)
    (define end (* 4 count))
    (let loop ([i 3])
      (cond
        [(fx>= i end) #f]
        [(infinite-at? chunk i) (+ start (quotient i 4))]
        [else (loop (fx+ i 4))]))))

(module+ test
  (require (only-in ffi/vector f32vector f32vector-set! make-f32vector)
           rackunit)

  (test-case "infinities are found at any place, and nothing else is"
    (check-false (f32vector-infinity-index (f32vector)))
    (check-false (f32vector-infinity-index
                  (f32vector 0.0 +nan.0 -0.0 3.4028234663852886e38 -3.4028234663852886e38 1.0)))
    (for* ([n (in-list '(1 16383 16384 16385 40000))]
           [i (in-list (list 0 (quotient n 2) (sub1 n)))]
           [infinity (in-list '(+inf.0 -inf.0))])
      (define v (make-f32vector n +nan.0))
      (f32vector-set! v i infinity)
      (check-equal? (f32vector-infinity-index v) i))))
