#!/usr/bin/env bash
#   scripts/docs-gate.sh    (xgboost installed, as in the dev shell)
# Builds the manual as the catalog does, with `raco setup`, and fails on any
# Scribble warning or broken link. Each lp-included example has its own `<*>`
# chunk and lp2 tags them all `(chunk "<*>:1")`; nothing links to them, so
# that collision alone is allowed.
set -euo pipefail

doc=$(racket -e '(display (build-path (collection-path "xgboost") "doc" "xgboost"))')
# A manual raco setup thinks current is not rebuilt, and its warnings not shown.
rm -rf "$doc"

rc=0
log=$(raco setup -j 2 --pkgs xgboost 2>&1) || rc=$?
echo "$log"
[ "$rc" -eq 0 ] || { echo "raco setup exited $rc." >&2; exit 1; }

warnings=$(grep -vF "WARNING: collected information for key multiple times: '(elem (chunk \"<*>:1\"));" <<<"$log" \
             | grep -iE "multiple times|undefined tag|warning" || true)
badlinks=$(grep -l 'class="badlink"' "$doc"/*.html || true)
if [ -n "$warnings$badlinks" ]; then
  echo "Scribble warned while building the manual:" >&2
  [ -z "$warnings" ] || echo "$warnings" >&2
  [ -z "$badlinks" ] || echo "broken links in: $badlinks" >&2
  exit 1
fi
echo "Manual built without warnings: $doc"
