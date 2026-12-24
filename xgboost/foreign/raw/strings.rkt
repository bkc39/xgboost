#lang racket/base

;; Lists of strings as C arrays.

(require ffi/unsafe)

(provide call-with-strings)

;; One 'raw block: the `char*` array, then the strings it points to.
(define (strings->block strs)
  (define encoded (map string->bytes/utf-8 strs))
  (define table-size (* (length encoded) (ctype-sizeof _pointer)))
  (define size
    (for/fold ([size table-size]) ([bs (in-list encoded)])
      (+ size (bytes-length bs) 1)))
  (define block (malloc (max 1 size) 'raw))
  (for/fold ([offset table-size] #:result block)
            ([bs (in-list encoded)] [i (in-naturals)])
    (define end (+ offset (bytes-length bs)))
    (ptr-set! block _pointer i (ptr-add block offset))
    (memcpy (ptr-add block offset) bs (bytes-length bs))
    (ptr-set! block _byte end 0)
    (add1 end)))

;; Calls `proc` with `strs` as a `const char* const*`, valid until `proc`
;; returns.  `(_list i _string/utf-8)` would store the addresses of byte strings
;; that a collection moves.  `proc` must not run a log callback.
(define (call-with-strings strs proc)
  (define block #f)
  (dynamic-wind (lambda () (set! block (strings->block strs)))
                (lambda () (proc block))
                (lambda () (free block))))
