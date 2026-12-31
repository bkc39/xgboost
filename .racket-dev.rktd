;; Gates for the racket-dev plugin's runner (hooks/gate.rkt) and pre-push hook.
;; nix reads the git-tracked tree, so stage new files before any gate.
((shell "nix develop --command")
 (base-ref "origin/master")
 (gates
  (compile  "raco make -j 2 xgboost/main.rkt xgboost/foreign.rkt xgboost/plot.rkt xgboost/plot/*.rkt xgboost/private/*.rkt xgboost/tests/*.rkt xgboost/examples/test/*.rkt")
  (resyntax "scripts/resyntax-gate.sh ${RESYNTAX_BASE:-origin/master}")
  (review   "scripts/review-gate.sh")
  (gate-scripts "scripts/test-gates.sh")
  (test     "env OMP_NUM_THREADS=4 OMP_WAIT_POLICY=passive raco test -j 2 xgboost/")
  (docs     "scripts/docs-gate.sh")
  (check    "nix flake check --max-jobs 2 --cores 4"))
 (push-gates (compile resyntax review gate-scripts test docs)))
