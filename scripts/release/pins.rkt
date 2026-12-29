#lang racket/base

(require (only-in racket/match == match match-define)
         racket/runtime-path
         (only-in setup/getinfo get-info/full)
         (only-in threading ~>)
         (only-in version/utils version<?)
         (only-in "../../xgboost/private/cuda-wheel.rkt"
                  cuda-wheel-cuda
                  cuda-wheel-version
                  current-cuda-wheels)
         (only-in "../../xgboost/private/native-library.rkt" abi-version))

(provide (struct-out download)
         (struct-out pin)
         abi-problem
         check-tag
         check-versions
         header-download
         native-dir
         platform-pin
         repository
         upstream-version)

(struct download (url sha256 size members) #:transparent)
(struct pin (platform image downloads) #:transparent)

(define-runtime-path pins-file "pins.rktd")
(define-runtime-path repository "../..")

(define (list->download fields)
  (match-define (list (list 'url url) (list 'sha256 sha256) (list 'size size) (cons 'members members))
    fields)
  (download url sha256 size members))

(define (list->pin fields)
  (match-define (list platform (list 'image image) (cons 'downloads downloads)) fields)
  (pin platform image (map list->download downloads)))

(define-values (upstream-version header-download pins)
  (match (call-with-input-file* pins-file read)
    [(list (list 'version version) (cons 'headers headers) (cons 'platforms platforms))
     (values version (list->download headers) (map list->pin platforms))]))

(define (platform-pin platform)
  (or (for/first ([p (in-list pins)]
                  #:when (equal? (pin-platform p) platform))
        p)
      (raise-user-error 'release "no pins for ~a" platform)))

(define (native-dir platform)
  (build-path repository "native" (string-append "xgboost-" platform)))

(define (info-ref dir key)
  ((get-info/full dir) key))

(define (header-abi-version)
  (define header (build-path repository "cpp" "include" "xgbcompat" "c_api" "global.h"))
  (match-define (list _ digits)
    (call-with-input-file* header
                           (lambda (in) (regexp-match #px"#define XGB_ABI_VERSION (\\d+)" in))))
  (~> digits bytes->string/utf-8 string->number))

(define (abi-order-problem older newer)
  (match-define (list old-abi old) older)
  (match-define (list abi new) newer)
  (and (not (and (< old-abi abi) (version<? old new)))
       (format "ABI ~a needs a native-version later than ABI ~a's ~a, not ~a" abi old-abi old new)))

(define (abi-problem history header racket native)
  (match-define (list _ ... (list latest first-native)) history) ;; noqa
  (cond
    [(not (= header racket))
     (format "XGB_ABI_VERSION is ~a, but native-library.rkt's abi-version is ~a" header racket)]
    [(not (= latest racket))
     (format "native-abi-versions ends at ABI ~a: add ABI ~a, with the new native-version it ships in"
             latest
             racket)]
    [(version<? native first-native)
     (format "ABI ~a ships in native-version ~a, but native-version is ~a"
             latest
             first-native
             native)]
    [else
     (for/or ([older (in-list history)]
              [newer (in-list (cdr history))])
       (abi-order-problem older newer))]))

(define (check-versions)
  (define xgboost (build-path repository "xgboost"))
  (define wanted (info-ref xgboost 'native-version))
  (for ([p (in-list pins)])
    (define found (info-ref (native-dir (pin-platform p)) 'version))
    (unless (equal? found wanted)
      (raise-user-error 'release
                        "native/xgboost-~a is version ~a, but xgboost's native-version is ~a"
                        (pin-platform p)
                        found
                        wanted)))
  (define problem
    (abi-problem (info-ref xgboost 'native-abi-versions) (header-abi-version) abi-version wanted))
  (when problem
    (raise-user-error 'release "~a" problem))
  (for ([wheel (in-list (current-cuda-wheels))])
    (unless (equal? (cuda-wheel-version wheel) upstream-version)
      (raise-user-error
       'release
       "xgboost/private/cuda-~a-wheel.rktd is for XGBoost ~a, but the shim is built for ~a"
       (cuda-wheel-cuda wheel)
       (cuda-wheel-version wheel)
       upstream-version)))
  (values wanted (info-ref xgboost 'version)))

(define (check-tag tag native version)
  (define native-tag (string-append "v" native))
  (match tag
    ["" (values "" "")]
    [(== native-tag) (values native-tag "")]
    [(== (string-append "v" version)) (values "" native-tag)]
    [_
     (raise-user-error 'release
                       "~a names neither the native version (~a) nor xgboost's (v~a)"
                       tag
                       native-tag
                       version)]))

(module+ main
  (match-define (vector tag) (current-command-line-arguments))
  (define-values (native version) (check-versions))
  (define-values (drafted published) (check-tag tag native version))
  (printf "drafted=~a\npublished=~a\n" drafted published))
