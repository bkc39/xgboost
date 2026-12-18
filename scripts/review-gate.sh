#!/usr/bin/env bash
#   scripts/review-gate.sh    (from the repository root)
# raco review over the package's .rkt files. It reads a literate example
# (#lang scribble/lp2) chunk by chunk, so the `run-example` one chunk defines
# and another provides reads as unused; that finding alone is dropped there.
set -euo pipefail

mapfile -d '' files < <(find xgboost -name '*.rkt' -not -path '*/compiled/*' -print0 | sort -z)
out=$(raco-review "${files[@]}" 2>&1) || true
findings=$(grep -vE "(^|/)xgboost/examples/[0-9]{2}-[^/]+\.rkt:[0-9]+:[0-9]+:warning:identifier 'run-example' is never used$" \
             <<<"$out" || true)
if [ -n "$findings" ]; then
  echo "$findings"
  exit 1
fi
echo "raco review: no findings in ${#files[@]} files."
