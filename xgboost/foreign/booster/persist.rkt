#lang racket/base

;; Booster persistence: model save/load to and from filesystem paths and
;; bytes, full-state serialize/unserialize snapshots, and JSON config
;; round-trips.

(require "../error.rkt"
         "../raw/booster.rkt"
         (only-in "kept-predictions.rkt" outdate-predictions!)
         (only-in "output-widths.rkt" forget-output-widths!))

(provide booster-save-model!
         booster-load-model!
         booster-save-model-to-bytes
         booster-load-model-from-bytes!
         booster-serialize-to-bytes
         booster-unserialize-from-bytes!
         booster-save-json-config
         booster-load-json-config!)

(define (booster-save-model! h path)
  (xgb-check 'booster-save-model! (xgb-booster-save-model/raw h path)))

(define (booster-load-model! h path)
  (outdate-predictions! h)
  (forget-output-widths! h)
  (xgb-check 'booster-load-model! (xgb-booster-load-model/raw h path)))

;; Serialize a booster to a fresh bytes object.  `format` is "ubj" (compact
;; binary, default) or "json" (human-readable).  Same size-then-fill dance
;; as predict: probe to get the required length, allocate, refill.
(define (booster-save-model-to-bytes h #:format [fmt "ubj"])
  (define config (string-append "{\"format\":\"" fmt "\"}"))
  (copy-bytes-result 'booster-save-model-to-bytes
                     (lambda (capacity buf)
                       (xgb-booster-save-model-to-buffer/raw h config capacity buf))))

(define (copy-bytes-result who raw)
  (define-values (rc len) (xgb-probe who (raw 0 (make-bytes 0))))
  (cond
    [(= rc xgb-ok) (make-bytes len)]
    [else
     (define buf (make-bytes len))
     (define len2 (xgb-check who (raw len buf)))
     (unless (= len2 len)
       (error who "expected ~a bytes, got ~a" len len2))
     buf]))

(define (booster-load-model-from-bytes! h buf)
  (outdate-predictions! h)
  (forget-output-widths! h)
  (xgb-check 'booster-load-model-from-bytes!
             (xgb-booster-load-model-from-buffer/raw h buf)))

;; Snapshot the full booster state (including training caches and iteration
;; counters), so an unserialized handle can keep calling
;; `booster-update-one-iter!` and produce the same trajectory as the
;; original.  Same size-then-fill probe as booster-save-model-to-bytes.
(define (booster-serialize-to-bytes h)
  (copy-bytes-result 'booster-serialize-to-bytes
                     (lambda (capacity buf)
                       (xgb-booster-serialize-to-buffer/raw h capacity buf))))

(define (booster-unserialize-from-bytes! h buf)
  (outdate-predictions! h)
  (forget-output-widths! h)
  (xgb-check 'booster-unserialize-from-bytes!
             (xgb-booster-unserialize-from-buffer/raw h buf)))

(define (booster-save-json-config h)
  (copy-string-result 'booster-save-json-config
                      (lambda (capacity buf)
                        (xgb-booster-save-json-config/raw h capacity buf))))

(define (booster-load-json-config! h config)
  (forget-output-widths! h)
  (xgb-check 'booster-load-json-config!
             (xgb-booster-load-json-config/raw h config)))
