#!/usr/bin/env bash
#   scripts/review-gate.sh    (from the repository root)
set -euo pipefail

mapfile -d '' files < <(find xgboost -name '*.rkt' -not -path '*/compiled/*' -print0 | sort -z)
rc=0
out=$(raco-review "${files[@]}" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] && [ -z "$out" ]; then
  echo "raco-review exited $rc without output." >&2
  exit 1
fi
findings=$(grep -vE "(^|/)xgboost/examples/[0-9]{2}-[^/]+\.rkt:[0-9]+:[0-9]+:warning:identifier 'run-example' is never used$" \
             <<<"$out" || true)
if [ -n "$findings" ]; then
  echo "$findings"
  exit 1
fi
echo "raco review: no findings in ${#files[@]} files."
