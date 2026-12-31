#lang racket/base

;; Raw global XGBoost APIs: version, last-error, build info, global config,
;; and the shim's log queues.

(require ffi/unsafe
         "library.rkt")

(provide xgb-version/raw
         xgb-last-error/raw
         xgb-build-info/raw
         xgb-get-global-config/raw
         xgb-set-global-config/raw
         xgb-log-capture-begin/raw
         xgb-log-capture-end/raw
         xgb-log-capture-thread/raw
         xgb-log-drain/raw)

(define-xgb xgb-version/raw
  (_fun -> _string/utf-8)
  #:c-id xgb_version)

;; XGBoost may quote bytes of its input that are not UTF-8.
(define-xgb xgb-last-error/raw
  (_fun -> (message : _bytes) -> (bytes->string/utf-8 message #\uFFFD))
  #:c-id xgb_last_error)

(define-xgb xgb-build-info/raw
  (_fun (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len))
  #:c-id xgb_build_info)

(define-xgb xgb-get-global-config/raw
  (_fun (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len))
  #:c-id xgb_get_global_config)

(define-xgb xgb-set-global-config/raw
  (_fun _string/utf-8 -> _int)
  #:c-id xgb_set_global_config)

(define-xgb xgb-log-capture-begin/raw
  (_fun -> _int)
  #:c-id xgb_log_capture_begin)

(define-xgb xgb-log-capture-thread/raw
  (_fun -> _int)
  #:c-id xgb_log_capture_thread)

(define-xgb xgb-log-capture-end/raw
  (_fun -> _int)
  #:c-id xgb_log_capture_end)

(define-xgb xgb-log-drain/raw
  (_fun (capacity : _uint64)
        (buf : _bytes)
        (out-len : (_ptr o _uint64))
        (out-count : (_ptr o _uint64))
        -> (rc : _int)
        -> (values rc out-len out-count))
  #:c-id xgb_log_drain)
