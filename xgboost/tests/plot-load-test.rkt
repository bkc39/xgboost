#lang racket/base

;; `xgboost` loads without the plot library, and `xgboost/plot` without a display.

(module+ test
  (require rackunit)

  ;; With void, the modules are declared and not run.
  (define (declares? module . others)
    (parameterize ([current-namespace (make-base-empty-namespace)])
      (dynamic-require module (void))
      (for/list ([other (in-list others)]) (module-declared? other #f))))

  (check-equal? (declares? 'xgboost 'plot/no-gui 'plot/utils 'pict 'racket/draw) '(#f #f #f #f))
  (check-equal? (declares? 'xgboost/plot 'plot/no-gui 'racket/gui/base) '(#t #f)))
