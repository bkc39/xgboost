#lang racket/base

(require (only-in threading ~>))

(provide current-native-platform)

(define current-native-platform
  (make-parameter
   (~> (system-library-subpath #f) path->string (regexp-replace #rx"-natipkg$" _ ""))))
