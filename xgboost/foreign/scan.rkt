#lang racket/base

;; Looks through many elements, and is much faster than `f32vector-ref`. An infinity is found
;; by its bytes.

(require (only-in ffi/unsafe _float memcpy ptr-ref)
         (only-in ffi/vector f32vector->cpointer f32vector-length)
         (only-in racket/fixnum fx+ fx- fx= fx>= fxand)
         (only-in racket/flonum fl=))

(provide f32vector-has-values?
         f32vector-infinity-index)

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

;; Whether at least `least` elements are neither NaN nor `marker`. It stops at the last of them.
(define (f32vector-has-values? v least marker)
  (define n (f32vector-length v))
  (define elements (f32vector->cpointer v))
  (define (value? x)
    (and (fl= x x) (not (fl= x marker))))
  (let loop ([i 0] [wanted least])
    (cond
      [(zero? wanted) #t]
      [(fx= i n) #f]
      [else (loop (fx+ i 1) (if (value? (ptr-ref elements _float i)) (sub1 wanted) wanted))])))

(module+ test
  (require (only-in ffi/vector f32vector f32vector-set! make-f32vector)
           rackunit)

  (test-case "missing elements are no values"
    (define v (f32vector 1.0 +nan.0 0.0 -5.0 +inf.0 2.0))
    (for ([(marker values) (in-hash (hasheqv +nan.0 5 0.0 4 -0.0 4 +inf.0 4 7.0 5))])
      (check-true (f32vector-has-values? v values marker))
      (check-false (f32vector-has-values? v (add1 values) marker)))
    (check-true (f32vector-has-values? (f32vector) 0 +nan.0))
    (check-false (f32vector-has-values? (f32vector) 1 +nan.0)))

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
