#lang racket/base

;; racket scripts/release/train.rkt [cpu|cuda]
;; trains a model, and fails if the build of XGBoost loaded is not the one named.

(require (only-in json string->jsexpr)
         (only-in racket/list remove-duplicates)
         (only-in racket/match match)
         (only-in racket/port port->string)
         (only-in threading ~>)
         (only-in xgboost
                  booster-config
                  cuda-available?
                  make-dmatrix
                  predict
                  train
                  xgboost-version))

(define build (if (cuda-available?) "cuda" "cpu"))
(match (current-command-line-arguments)
  [(vector) (void)]
  [(vector wanted)
   (unless (equal? build wanted)
     (raise-user-error 'train "loaded the ~a build of XGBoost, not the ~a one" build wanted))])

;; What Linux has mapped, whatever the loader was asked for.
(define process-maps "/proc/self/maps")

(define (mapped name)
  (remove-duplicates (regexp-match* (pregexp (format "(?m:/\\S.*/~a[.]so[.0-9]*$)" (regexp-quote name)))
                                    (call-with-input-file* process-maps port->string))))

(define library
  (cond
    [(file-exists? process-maps)
     (match (mapped "libxgboost")
       [(list library) library]
       [libraries (raise-user-error 'train "one libxgboost should be loaded, not ~a" libraries)])]
    [else "its package"]))

(define labels '(3.5 3.5 6.5 2.0))
(define data (make-dmatrix '((1.0 2.0 0.5) (2.0 1.0 1.5) (3.0 0.5 0.0) (0.5 3.0 2.0)) #:labels labels))
(define booster
  (train data
         #:objective "reg:squarederror"
         #:eta 0.5
         #:rounds 50
         #:verbosity 0
         #:params `((device . ,build) (min_child_weight . 0) (lambda . 0))))
(define device
  (~> (booster-config booster)
      string->jsexpr
      (hash-ref 'learner)
      (hash-ref 'generic_param)
      (hash-ref 'device)))

(define predictions
  (for/list ([p (predict booster data)])
    p))
(for ([p (in-list predictions)]
      [label (in-list labels)])
  (unless (< (abs (- p label)) 0.05)
    (raise-user-error 'train "predicted ~a for ~a" predictions labels)))
(printf "Racket ~a: XGBoost ~a (~a build, on ~a) from ~a predicts ~a\n"
        (version)
        (xgboost-version)
        build
        device
        library
        predictions)
(when (file-exists? process-maps)
  (printf "libstdc++: ~a\n" (mapped "libstdc++")))
