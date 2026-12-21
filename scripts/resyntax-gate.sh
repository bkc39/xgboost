#!/usr/bin/env bash
#   scripts/resyntax-gate.sh [BASE_REF]    (from the repository root, in the dev shell)
set -euo pipefail

base_ref=${1:-origin/master}
fork_point=$(git merge-base "$base_ref" HEAD)
# Resyntax diffs with --diff-filter=AM, which drops a renamed file.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=diff.renames GIT_CONFIG_VALUE_0=false

if ! command -v resyntax >/dev/null; then
  echo "resyntax: resyntax-gate.sh:0:0 [gate] the dev shell did not install the pinned Resyntax; see its log."
  exit 1
fi

flags=(--make --jobs "${RESYNTAX_JOBS:-$(($(nproc) < 4 ? $(nproc) : 4))}")
# The cache misses a change to a macro that an unchanged file uses.
[ -n "${CI-}" ] || flags+=(--cache "${XDG_CACHE_HOME:-$HOME/.cache}/resyntax")

rc=0
out=$(resyntax analyze "${flags[@]}" --local-git-repository . "$fork_point" \
        --analyzer-timeout 30000 2>&1) || rc=$?
echo "$out"
if [ "$rc" -ne 0 ]; then
  echo "resyntax: resyntax-gate.sh:0:0 [gate] Resyntax exited $rc without completing the analysis."
  exit 1
fi

status=0
broken=$(grep -B1 -E "^ encountered an error during (initial analysis|macro expansion)" <<<"$out" \
           | sed -n "s/^resyntax: skipping //p" | sort -u | paste -sd " " || true)
if [ -n "$broken" ]; then
  echo "resyntax: resyntax-gate.sh:0:0 [gate] could not analyze $broken; see each error above."
  status=1
fi
if grep -qE "resyntax: .*\.rkt:[0-9]+:[0-9]+ \[" <<<"$out"; then
  echo "Resyntax found suggestions. Apply them: resyntax fix --local-git-repository . $base_ref"
  status=1
fi
timeouts=$(grep -c "timed out" <<<"$out" || true)
if [ "$timeouts" -gt 0 ]; then
  echo "warning: the Resyntax analyzer timed out on $timeouts file(s); that part of the analysis was partial."
fi
[ "$status" -ne 0 ] || echo "Resyntax: no suggestions."
exit "$status"
