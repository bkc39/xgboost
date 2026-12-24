#lang racket/base

(require (only-in threading ~>))

(provide current-native-platform)

;; A Racket built by Nix on Apple silicon calls it aarch64-darwin.
(define (subpath->platform subpath)
  (~> subpath
      (regexp-replace #rx"-natipkg$" _ "")
      (regexp-replace #rx"^aarch64-darwin$" _ "aarch64-macosx")))

(define current-native-platform
  (make-parameter (~> (system-library-subpath #f) path->string subpath->platform) subpath->platform))
