#lang racket/base

;; Safe wrappers for the global XGBoost APIs: version, build info, global
;; config, and log-callback registration.

(require "error.rkt"
         "log.rkt"
         "raw/global.rkt")

(provide xgboost-version
         xgboost-build-info
         xgboost-get-global-config
         xgboost-set-global-config!
         xgboost-register-log-callback!)

(define (xgboost-version)
  (xgb-version/raw))

(define (xgboost-build-info)
  (copy-string-result 'xgboost-build-info xgb-build-info/raw))

(define (xgboost-get-global-config)
  (copy-string-result 'xgboost-get-global-config xgb-get-global-config/raw))

(define (xgboost-set-global-config! config)
  (check-ok (xgb-set-global-config/raw config)
            'xgboost-set-global-config!))

(define (xgboost-register-log-callback! proc)
  (cond
    [proc
     (check-ok (xgb-log-capture-begin/raw) 'xgboost-register-log-callback!)
     (set-log-sink! proc)]
    [else
     (deliver-log-lines!)
     (set-log-sink! #f)
     (check-ok (xgb-log-capture-end/raw) 'xgboost-register-log-callback!)]))
