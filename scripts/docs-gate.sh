#!/usr/bin/env bash
#   scripts/docs-gate.sh    (xgboost installed, as in the dev shell)
set -euo pipefail

# The manual's examples train. As for the tests: threads that spin crawl on a busy machine.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"

doc=$(racket -e '(display (build-path (collection-path "xgboost") "doc" "xgboost"))')
# A manual raco setup thinks current is not rebuilt, and its warnings not shown.
rm -rf "$doc"

rc=0
log=$(raco setup -j 2 --check-pkg-deps --pkgs xgboost 2>&1) || rc=$?
echo "$log"
[ "$rc" -eq 0 ] || { echo "raco setup exited $rc." >&2; exit 1; }

# lp2 tags the `<*>` chunks of every program alike; a link to one stays on its own page.
warnings=$(grep -vE "WARNING: collected information for key multiple times: '\(elem \(chunk \"<\*>:[0-9]+\"\)\);" <<<"$log" \
             | grep -iE "multiple times|undefined tag|warning" || true)
badlinks=$(grep -l 'class="badlink"' "$doc"/*.html || true)
if [ -n "$warnings$badlinks" ]; then
  echo "Scribble warned while building the manual:" >&2
  [ -z "$warnings" ] || echo "$warnings" >&2
  [ -z "$badlinks" ] || echo "broken links in: $badlinks" >&2
  exit 1
fi
echo "Manual built without warnings: $doc"

here=$(dirname "$0")
racket "$here/run-readme.rkt" "$here/../README.md"
echo "The programs of README.md run."
