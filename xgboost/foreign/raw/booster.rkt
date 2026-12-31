#lang racket/base

;; Booster: opaque handle.  Same allocator/deallocator pattern as DMatrix.
;; The cache argument to `create` is a list of DMatrix handles passed as a
;; C array of `void*`; `(_list i _DMatrix)` does the marshalling and feeds
;; the length via the auxiliary `_size` argument.
;; The allocators here run in uninterruptible mode, as those of dmatrix.rkt.  Some calls are in it
;; already, and a parallel thread cannot enter atomic mode there, as `allocator` does by itself.

(require ffi/unsafe
         ffi/unsafe/alloc
         ffi/vector
         syntax/parse/define
         "dmatrix.rkt"
         "library.rkt"
         "strings.rkt")

(provide _Booster
         _Booster/null ;; noqa
         Booster? ;; noqa
         xgb-booster-free/raw
         xgb-booster-create/raw
         xgb-booster-reset/raw
         xgb-booster-slice/raw
         xgb-booster-boosted-rounds/raw
         xgb-booster-num-feature/raw
         xgb-booster-set-param/raw
         xgb-booster-set-params/raw
         xgb-booster-update-one-iter/raw
         xgb-booster-train-one-iter/raw
         xgb-booster-refresh-predictions/raw
         prediction-shape
         xgb-booster-predict/raw
         xgb-booster-predict-from-dense/raw
         xgb-booster-predict-from-csr/raw
         xgb-booster-predict-from-columns/raw
         xgb-booster-save-model/raw
         xgb-booster-load-model/raw
         xgb-booster-save-model-to-buffer/raw
         xgb-booster-load-model-from-buffer/raw
         xgb-booster-serialize-to-buffer/raw
         xgb-booster-unserialize-from-buffer/raw
         xgb-booster-save-json-config/raw
         xgb-booster-load-json-config/raw
         xgb-booster-set-attr/raw
         xgb-booster-delete-attr/raw
         xgb-booster-get-attr/raw
         xgb-booster-get-attr-names/raw
         xgb-booster-set-str-feature-info/raw
         xgb-booster-get-str-feature-info/raw
         xgb-booster-dump-model/raw
         xgb-booster-dump-model-with-features/raw
         xgb-booster-feature-score/raw
         xgb-booster-find-split-in-bin/raw
         xgb-booster-eval-one-iter/raw)

(define-cpointer-type _Booster)

(define-xgb xgb-booster-free/raw
  (_fun _Booster -> _int)
  #:c-id xgb_booster_free
  #:wrap (deallocator))

(define-xgb xgb-booster-create/raw
  (_fun (cache : (_list i _DMatrix))
        (_size = (length cache))
        -> _Booster/null)
  #:c-id xgb_booster_create
  #:wrap (allocator xgb-booster-free/raw #:merely-uninterruptible? #t))

(define-xgb xgb-booster-reset/raw
  (_fun _Booster -> _int)
  #:c-id xgb_booster_reset)

(define-xgb xgb-booster-slice/raw
  (_fun _Booster _int _int _int -> _Booster/null)
  #:c-id xgb_booster_slice
  #:wrap (allocator xgb-booster-free/raw #:merely-uninterruptible? #t))

(define-xgb xgb-booster-boosted-rounds/raw
  (_fun _Booster (out : (_ptr o _int))
        -> (rc : _int)
        -> (values rc out))
  #:c-id xgb_booster_boosted_rounds)

(define-xgb xgb-booster-num-feature/raw
  (_fun _Booster (out : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out))
  #:c-id xgb_booster_num_feature)

(define-xgb xgb-booster-set-param/raw
  (_fun _Booster _string/utf-8 _string/utf-8 -> _int)
  #:c-id xgb_booster_set_param)

(define-xgb xgb-booster-set-params/raw
  (_fun _Booster _string/utf-8 -> _int)
  #:c-id xgb_booster_set_params)

(define-xgb xgb-booster-update-one-iter/raw
  (_fun _Booster _int _DMatrix -> _int)
  #:c-id xgb_booster_update_one_iter)

;; A collection moves a vector's memory, but none runs during these calls. So a
;; vector is itself the argument, never its address, and no function that takes
;; one may be #:blocking?.
(define _f32vector/null
  (make-ctype _pointer (lambda (v) (and v (f32vector->cpointer v))) #f))

(define (length/null v)
  (if v (f32vector-length v) 0))

(define-xgb xgb-booster-train-one-iter/raw
  (_fun _Booster
        _DMatrix
        _int
        (grad : _f32vector)
        (hess : _f32vector)
        (nrow : _uint64)
        (n-outputs : _uint64)
        -> _int)
  #:c-id xgb_booster_train_one_iter)

(define-xgb xgb-booster-refresh-predictions/raw
  (_fun _Booster _DMatrix -> _int)
  #:c-id xgb_booster_refresh_predictions)

(define max-prediction-dim 4)

;; Of the last two results of a predict function, which are garbage on rc=1.
(define (prediction-shape shape dim)
  (for/list ([i (in-range dim)])
    (u64vector-ref shape i)))

(define _output
  (_enum '(value margin contribs approx-contribs interactions leaf = 6)))

;; Every predict function takes the booster, the output, the first round and the
;; one after the last, its `input`s, and the vector for the predictions. rc=2:
;; that vector is smaller than the shape says, and untouched.
(define-syntax-parse-rule (define-predict name:id c-name:id input ...) ;; noqa
  (define-xgb name ;; noqa
    (_fun _Booster _output _uint64 _uint64
          input ...
          (_uint64 = (f32vector-length buf))
          (buf : _f32vector)
          (shape : (_u64vector o max-prediction-dim))
          (dim : (_ptr o _uint64))
          -> (rc : _int)
          -> (values rc shape dim))
    #:c-id c-name))

(define-predict xgb-booster-predict/raw xgb_booster_predict
  _DMatrix
  _bool)

(define-predict xgb-booster-predict-from-dense/raw xgb_booster_predict_from_dense
  (data : _f32vector)
  (nrow : _uint64)
  (ncol : _uint64)
  (missing : _real)
  (margin : _f32vector/null)
  (_uint64 = (length/null margin)))

(define-predict xgb-booster-predict-from-csr/raw xgb_booster_predict_from_csr
  (indptr : _u64vector)
  (_uint64 = (u64vector-length indptr))
  (indices : _u32vector)
  (data : _f32vector)
  (_uint64 = (f32vector-length data))
  (ncol : _uint64)
  (missing : _real)
  (margin : _f32vector/null)
  (_uint64 = (length/null margin)))

;; `table` is from `f32-column-table`.
(define-predict xgb-booster-predict-from-columns/raw xgb_booster_predict_from_columns
  (table : _pointer)
  (ncol : _uint64)
  (nrow : _uint64)
  (missing : _real)
  (margin : _f32vector/null)
  (_uint64 = (length/null margin)))

;; Save/load model to/from a filesystem path.  XGBoost picks the format
;; from the extension (.json or .ubj recommended).
(define-xgb xgb-booster-save-model/raw
  (_fun _Booster _path -> _int)
  #:c-id xgb_booster_save_model)

(define-xgb xgb-booster-load-model/raw
  (_fun _Booster _path -> _int)
  #:c-id xgb_booster_load_model)

;; save_model_to_buffer mirrors predict's "size-or-fill" contract.  Caller
;; allocates `buf` of `capacity` bytes; on rc=2, `out-len` is the required
;; capacity and nothing was copied.
(define-xgb xgb-booster-save-model-to-buffer/raw
  (_fun _Booster
        _string/utf-8
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len))
  #:c-id xgb_booster_save_model_to_buffer)

;; load_model_from_buffer takes a (data, len) pair.  We pass the bytes
;; pointer and length explicitly so Racket bytes objects round-trip without
;; assuming null-termination.
(define-xgb xgb-booster-load-model-from-buffer/raw
  (_fun _Booster
        (buf : _bytes)
        (_uint64 = (bytes-length buf))
        -> _int)
  #:c-id xgb_booster_load_model_from_buffer)

;; serialize_to_buffer captures full booster state (training caches +
;; iteration counters), so a snapshot taken mid-training can resume
;; update_one_iter calls in a fresh booster.  Same size-then-fill contract
;; as save_model_to_buffer.
(define-xgb xgb-booster-serialize-to-buffer/raw
  (_fun _Booster
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len))
  #:c-id xgb_booster_serialize_to_buffer)

(define-xgb xgb-booster-unserialize-from-buffer/raw
  (_fun _Booster
        (buf : _bytes)
        (_uint64 = (bytes-length buf))
        -> _int)
  #:c-id xgb_booster_unserialize_from_buffer)

(define-xgb xgb-booster-save-json-config/raw
  (_fun _Booster
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len))
  #:c-id xgb_booster_save_json_config)

(define-xgb xgb-booster-load-json-config/raw
  (_fun _Booster _string/utf-8 -> _int)
  #:c-id xgb_booster_load_json_config)

(define-xgb xgb-booster-set-attr/raw
  (_fun _Booster _string/utf-8 _string/utf-8 -> _int)
  #:c-id xgb_booster_set_attr)

(define-xgb xgb-booster-delete-attr/raw
  (_fun _Booster _string/utf-8 -> _int)
  #:c-id xgb_booster_delete_attr)

(define-xgb xgb-booster-get-attr/raw
  (_fun _Booster
        _string/utf-8
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        (found : (_ptr o _int))
        -> (rc : _int)
        -> (values rc out-len found))
  #:c-id xgb_booster_get_attr)

(define-xgb xgb-booster-get-attr-names/raw
  (_fun _Booster
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        (out-count : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len out-count))
  #:c-id xgb_booster_get_attr_names)

(define-xgb xgb-booster-set-str-feature-info/raw
  (_fun _Booster
        _string/utf-8
        _pointer
        _uint64
        -> _int)
  #:c-id xgb_booster_set_str_feature_info
  #:wrap (lambda (raw)
           (lambda (h field vals)
             (call-with-strings vals (lambda (block) (raw h field block (length vals)))))))

(define-xgb xgb-booster-get-str-feature-info/raw
  (_fun _Booster
        _string/utf-8
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        (out-count : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len out-count))
  #:c-id xgb_booster_get_str_feature_info)

(define-xgb xgb-booster-dump-model/raw
  (_fun _Booster
        _string/utf-8
        _int
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        (out-count : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len out-count))
  #:c-id xgb_booster_dump_model)

(define-xgb xgb-booster-dump-model-with-features/raw
  (_fun _Booster
        (feature-names : _pointer)
        (feature-types : _pointer)
        (feature-count : _uint64)
        _string/utf-8
        _int
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        (out-count : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len out-count))
  #:c-id xgb_booster_dump_model_with_features
  #:wrap (lambda (raw)
           (lambda (h names types fmt stats? capacity buf)
             (call-with-strings
              names
              (lambda (names-block)
                (call-with-strings
                 types
                 (lambda (types-block)
                   (raw h names-block types-block (length names)
                        fmt stats? capacity buf))))))))

(define-xgb xgb-booster-feature-score/raw
  (_fun _Booster
        _string/utf-8
        (feature-capacity : _uint64)
        (feature-buf : _bytes)
        (out-feature-len : (_ptr o _uint64))
        (out-n-features : (_ptr o _uint64))
        (shape-capacity : _uint64)
        (shape-buf : _u64vector)
        (out-dim : (_ptr o _uint64))
        (score-capacity : _uint64)
        (score-buf : _f32vector)
        (out-n-scores : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-feature-len out-n-features out-dim out-n-scores))
  #:c-id xgb_booster_feature_score)

(define _split-in-bin
  (_enum '(none numbers categories)))

(define-xgb xgb-booster-find-split-in-bin/raw
  (_fun _Booster _uint64 _uint64 _DMatrix
        (kind : (_ptr o _split-in-bin))
        (feature : (_ptr o _uint64))
        (value : (_ptr o _float))
        -> (rc : _int)
        -> (values rc kind feature value))
  #:c-id xgb_booster_find_split_in_bin)

;; XGBoosterEvalOneIter takes parallel arrays of DMatrix handles + names.
;; The C shim copies the result into `buf`; rc=2 / out-len communicates
;; the required size, mirroring predict + save_model_to_buffer.
(define-xgb xgb-booster-eval-one-iter/raw
  (_fun _Booster
        (iter : _int)
        (dmats : (_list i _DMatrix))
        (names : _pointer)
        (_size = (length dmats))
        (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len))
  #:c-id xgb_booster_eval_one_iter
  #:wrap (lambda (raw)
           (lambda (h iter dmats names capacity buf)
             (begin0
               (call-with-strings
                names
                (lambda (block) (raw h iter dmats block capacity buf)))
               ;; The C array of handles does not keep them alive.
               (void/reference-sink dmats)))))
