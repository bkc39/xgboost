#lang racket/base

;; DMatrix operations: shape queries, row slicing, binary save, quantile-cut
;; inspection, dense reconstruction (`dmatrix->list`), and the polars-style
;; `dmatrix-show` pretty-printer.

(require ffi/vector
         (only-in racket/list make-list)
         (only-in racket/match match)
         racket/string
         "../array-interface.rkt"
         "../error.rkt"
         "../pointer.rkt"
         "../raw/dmatrix.rkt"
         "../structs.rkt"
         "metadata.rkt")

(provide dmatrix-slice
         dmatrix-nrow
         dmatrix-ncol
         dmatrix-num-non-missing
         dmatrix-save-binary!
         dmatrix-get-quantile-cut
         dmatrix->list
         dmatrix-show)

(define (dmatrix-nrow dm) (dmatrix-rows dm))
(define (dmatrix-ncol dm) (dmatrix-cols dm))

(define s32-limit (expt 2 31))

(define (check-rows who vals dm)
  (define upper (min (dmatrix-rows dm) s32-limit))
  (for ([v (in-list vals)])
    (unless (exact-integer? v)
      (raise-argument-error who "exact-integer?" v))
    (unless (and (<= 0 v) (< v upper))
      (raise-range-error who "dmatrix" "row " v dm 0 (sub1 upper))))
  vals)

(define (row-indices->s32vector who xs dm)
  (match xs
    [(? s32vector?) (check-rows who (s32vector->list xs) dm) xs]
    [(? vector?) (list->s32vector (check-rows who (vector->list xs) dm))]
    [_ (list->s32vector (check-rows who xs dm))]))

;; XGBoost takes the weights of the rows by their numbers, unless there is one for each
;; query, and reads past the end of a vector with fewer.
(define (check-weights who dm)
  (define weights (f32vector-length (dmatrix-get-float-info dm "weight")))
  (define rows (dmatrix-rows dm))
  (define queries (max 0 (sub1 (u32vector-length (dmatrix-get-uint-info dm "group_ptr")))))
  (unless (memv weights (list 0 rows queries))
    (raise-arguments-error who
                           "the weights are neither one for each row nor one for each query"
                           "weights" weights
                           "rows" rows
                           "queries" queries)))

(define (dmatrix-slice h rows #:allow-groups? [allow-groups? #f])
  (define idx (row-indices->s32vector 'dmatrix-slice rows h))
  (check-weights 'dmatrix-slice h)
  (wrap-dmatrix
   (xgb-handle 'dmatrix-slice
               (xgb-dmatrix-slice/raw h idx (if allow-groups? 1 0)))))

(define (dmatrix-num-non-missing h)
  (xgb-check 'dmatrix-num-non-missing (xgb-dmatrix-num-non-missing/raw h)))

(define (dmatrix-save-binary! h path #:silent? [silent? #t])
  (xgb-check 'dmatrix-save-binary!
             (xgb-dmatrix-save-binary/raw h path (if silent? 1 0))))

(define (dmatrix-get-quantile-cut h [config "{}"])
  (define who 'dmatrix-get-quantile-cut)
  (define-values (rc indptr-len data-len)
    (xgb-probe who (xgb-dmatrix-get-quantile-cut/raw h config 0 (make-bytes 0) 0 (make-bytes 0))))
  (cond
    [(= rc xgb-ok) (values (u64vector) (f32vector))]
    [else (fill-quantile-cut who h config indptr-len data-len)]))

(define (fill-quantile-cut who h config indptr-len data-len)
  (define indptr-buf (make-bytes indptr-len))
  (define data-buf (make-bytes data-len))
  (define-values (indptr-len2 data-len2 indptr data)
    (xgb-check who
               (with-borrowed h ([(rc indptr-len2 data-len2)
                                  (xgb-dmatrix-get-quantile-cut/raw h config
                                                                    indptr-len indptr-buf
                                                                    data-len data-buf)])
                 (define filled?
                   (and (= rc xgb-ok) (= indptr-len2 indptr-len) (= data-len2 data-len)))
                 (values rc
                         indptr-len2
                         data-len2
                         (and filled? (array-interface->u64vector (bytes->string/utf-8 indptr-buf)))
                         (and filled? (array-interface->f32vector (bytes->string/utf-8 data-buf)))))))
  (unless (and indptr data)
    (error who "expected ~a/~a bytes, got ~a/~a" indptr-len data-len indptr-len2 data-len2))
  (values indptr data))

(define (dmatrix->list h)
  (define nrow (dmatrix-nrow h))
  (define ncol (dmatrix-ncol h))
  (define nnz (dmatrix-num-non-missing h))
  (if (zero? nnz)
      (for/list ([_ (in-range nrow)]) (make-list ncol +nan.0))
      (present-cells h nrow ncol nnz)))

(define (present-cells h nrow ncol nnz)
  (define indptr (make-u64vector (+ nrow 1)))
  (define indices (make-u32vector nnz))
  (define data (make-f32vector nnz))
  (xgb-check 'dmatrix->list
             (xgb-dmatrix-get-data-as-csr/raw h "{}" indptr indices data))
  (for/list ([r (in-range nrow)])
    (define row (make-vector ncol +nan.0))
    (for ([k (in-range (u64vector-ref indptr r)
                       (u64vector-ref indptr (+ r 1)))])
      (vector-set! row (u32vector-ref indices k) (f32vector-ref data k)))
    (vector->list row)))

;; List of float info fields we probe when showing a DMatrix.  XGBoost
;; returns an empty vector for unset fields, so trying them all is cheap.
(define dmatrix-known-float-info-fields
  '("label" "weight" "base_margin" "label_lower_bound" "label_upper_bound"))

(define dmatrix-show-preview-head 8)
(define dmatrix-show-preview-tail 4)

(define (f32vector->preview-string vec)
  (define n (f32vector-length vec))
  (define (el i) (number->string (f32vector-ref vec i)))
  (cond
    [(<= n (+ dmatrix-show-preview-head dmatrix-show-preview-tail))
     (string-join (for/list ([i (in-range n)]) (el i)) " ")]
    [else
     (define head
       (string-join (for/list ([i (in-range dmatrix-show-preview-head)])
                      (el i))
                    " "))
     (define tail
       (string-join (for/list ([i (in-range (- n dmatrix-show-preview-tail)
                                            n)])
                      (el i))
                    " "))
     (format "~a ... ~a  (len=~a)" head tail n)]))

(define dmatrix-show-max-rows 4)
(define dmatrix-show-max-cols 4)

(define (format-cell v)
  (cond
    [(not (= v v)) "NaN"]              ; NaN is the only value != itself
    [else (real->decimal-string v 4)]))

(define (pad-left s width)
  (define pad (- width (string-length s)))
  (if (<= pad 0) s (string-append (make-string pad #\space) s)))

(define (dmatrix-show h [port (current-output-port)])
  (define nrow (dmatrix-nrow h))
  (define ncol (dmatrix-ncol h))
  (fprintf port "DMatrix ~ax~a\n" nrow ncol)
  (for ([field (in-list dmatrix-known-float-info-fields)])
    (define vals (dmatrix-get-float-info h field))
    (when (> (f32vector-length vals) 0)
      (fprintf port "  ~a: [~a]\n" field (f32vector->preview-string vals))))
  (when (and (> nrow 0) (> ncol 0))
    (define row-cutoff (min nrow dmatrix-show-max-rows))
    (define col-cutoff (min ncol dmatrix-show-max-cols))
    (define cols-truncated? (> ncol col-cutoff))
    (define rows-truncated? (> nrow row-cutoff))
    (define row-tail (if cols-truncated? " ..." ""))
    ;; Two-pass: format every cell in the preview window, then right-align to
    ;; the max width so columns line up like a polars dataframe preview.
    (define formatted-rows
      (for/list ([row (in-list (dmatrix->list h))]
                 [_r (in-range row-cutoff)])
        (for/list ([v (in-list row)]
                   [_c (in-range col-cutoff)])
          (format-cell v))))
    (define col-width
      (for*/fold ([w 0])
                 ([row (in-list formatted-rows)]
                  [cell (in-list row)])
        (max w (string-length cell))))
    (for ([row (in-list formatted-rows)])
      (define cells (for/list ([cell (in-list row)]) (pad-left cell col-width)))
      (fprintf port "  ~a~a\n" (string-join cells " ") row-tail))
    (when rows-truncated?
      (fprintf port "  ...\n"))))
