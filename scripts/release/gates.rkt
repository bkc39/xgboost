#lang racket/base

(require (only-in racket/file file->bytes)
         (only-in racket/list append-map remove-duplicates)
         (only-in racket/match match match* match-define)
         (only-in racket/port with-output-to-string)
         (only-in racket/string string-prefix? string-split string-trim)
         (only-in racket/system system*)
         (only-in threading ~>))

(provide (struct-out binary)
         binary-problems
         inspect-binary
         needed-versions
         leaked-paths
         version<=?)

(struct binary (name machine needed rpaths versions leaks size) #:transparent)

(define size-limit 20000000)

(define shim-rpaths
  (hash "x86_64-linux" '("$ORIGIN/xgboost/lib")
        "aarch64-linux" '("$ORIGIN/xgboost/lib")
        "aarch64-macosx" '("@loader_path" "@loader_path/xgboost/lib")))

;; Homebrew's libomp is upstream's own choice; the shim's rpath backs it up.
(define upstream-rpaths
  '("$ORIGIN/../../xgboost.libs" "$ORIGIN/." "/opt/homebrew/opt/libomp/lib" "@loader_path/"))

(define machines
  (hash "x86_64-linux" "Advanced Micro Devices X86-64"
        "aarch64-linux" "AArch64"
        "aarch64-macosx" "arm64"))

(define system-libraries
  '(#rx"^(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc[+][+])[.]so[.][0-9]+$"
    #rx"^ld-linux-(x86-64|aarch64)[.]so[.][0-9]$"
    #rx"^/usr/lib/lib(c[+][+][.]1|System[.]B)[.]dylib$"))

(define version-limits
  (hash "GLIBC" "2.17" "GLIBCXX" "3.4.19" "CXXABI" "1.3.7" "GCC" "4.8.0" "macOS" "12.0"))

(define (version->list version)
  (map string->number (string-split version ".")))

(define (version<=? a b)
  (let loop ([as (version->list a)]
             [bs (version->list b)])
    (match* (as bs)
      [('() _) #t]
      [((cons a as) '()) (and (zero? a) (loop as '()))]
      [((cons a as) (cons b bs)) (or (< a b) (and (= a b) (loop as bs)))])))

(define (leaked-paths bytes)
  (~> #px#"/(?:nix/store|home|Users|root)/[A-Za-z0-9._+-]+"
      (regexp-match* bytes)
      (map bytes->string/latin-1 _)
      remove-duplicates))

(define (version-problems versions)
  (for/list ([entry (in-list versions)]
             #:do [(match-define (cons family version) entry)
                   (define limit (hash-ref version-limits family "0"))]
             #:unless (version<=? version limit))
    (format "needs ~a ~a, above ~a" family version limit)))

(define (needed-problems needed shipped)
  (for/list ([library (in-list needed)]
             #:unless (member (regexp-replace #rx"^@rpath/" library "") shipped)
             #:unless (ormap (lambda (rx) (regexp-match? rx library)) system-libraries))
    (format "needs ~a, which the package does not hold" library)))

(define (binary-problems b platform shipped #:shim? shim?)
  (match-define (binary name machine needed rpaths versions leaks size) b)
  (define allowed (if shim? (hash-ref shim-rpaths platform) upstream-rpaths))
  (define problems
    (append (if (equal? machine (hash-ref machines platform))
                '()
                (list (format "is built for ~a" machine)))
            (needed-problems needed shipped)
            (for/list ([rpath (in-list rpaths)]
                       #:unless (member rpath allowed))
              (format "has the rpath ~a" rpath))
            (if (and shim? (null? rpaths))
                '("has no rpath to libxgboost")
                '())
            (version-problems versions)
            (if shim?
                (map (lambda (path) (format "names the build path ~a" path)) leaks)
                '())
            (if (< size size-limit)
                '()
                (list (format "is ~a bytes, over ~a" size size-limit)))))
  (map (lambda (problem) (string-append name " " problem)) problems))

(define (run tool . args)
  (define path
    (or (find-executable-path tool) (raise-user-error 'gates "~a is not installed" tool)))
  (with-output-to-string
   (lambda ()
     (unless (apply system* path args)
       (raise-user-error 'gates "~a failed on ~a" tool args)))))

(define (matches rx text)
  (~> rx (regexp-match* text #:match-select cadr) remove-duplicates (map string-trim _)))

;; What libstdc++ defines comes first, and is no need of its own.
(define (needed-versions versions-text)
  (match (regexp-match #rx"Version needs section.*" versions-text)
    [#f '()]
    [(list needs)
     (for/list ([m (in-list (~> #px"\\b(GLIBC|GLIBCXX|CXXABI|GCC)_([0-9.]+)\\b"
                                (regexp-match* needs #:match-select cdr)
                                remove-duplicates))])
       (match-define (list family version) m)
       (cons family version))]))

(define (inspect-elf path)
  (match-define (cons machine _) (matches #px"Machine:\\s*([^\n]+)" (run "readelf" "-hW" path)))
  (define dynamic (run "readelf" "-dW" path))
  (values machine
          (matches #px"\\(NEEDED\\)[^\n]*\\[([^]]+)\\]" dynamic)
          (append-map (lambda (paths) (string-split paths ":"))
                      (matches #px"\\(R(?:UN)?PATH\\)[^\n]*\\[([^]]+)\\]" dynamic))
          (needed-versions (run "readelf" "-VW" path))))

(define (inspect-macho path)
  (match-define (cons machine _)
    (matches #px"architecture: (\\S+)" (run "lipo" "-info" path)))
  (define commands (run "otool" "-l" path))
  (define id (matches #px"cmd LC_ID_DYLIB\n[^\n]*\n\\s*name (\\S+)" commands))
  (values machine
          (filter (lambda (library) (not (member library id)))
                  (matches #px"(?m:^\\s+(\\S+) \\(compatibility)" (run "otool" "-L" path)))
          (matches #px"cmd LC_RPATH\n[^\n]*\n\\s*path (\\S+)" commands)
          (map (lambda (version) (cons "macOS" version)) (matches #px"minos (\\S+)" commands))))

(define (inspect-binary path name platform)
  (define-values (machine needed rpaths versions)
    (if (string-prefix? platform "aarch64-macosx")
        (inspect-macho path)
        (inspect-elf path)))
  (binary name machine needed rpaths versions (leaked-paths (file->bytes path)) (file-size path)))
