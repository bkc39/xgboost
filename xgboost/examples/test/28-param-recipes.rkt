#lang racket/base

(module+ test
  (require rackunit
           "../28-param-recipes.rkt")

  (check > (rise free) 0.5)
  (check <= (rise constrained) 0.0)
  (for ([interaction (in-list (largest-interactions ungrouped))])
    (check > interaction 0.05))
  (for ([interaction (in-list (largest-interactions grouped))])
    (check < interaction 1e-4))
  (check < model-rmse (- mean-rmse 5)))
