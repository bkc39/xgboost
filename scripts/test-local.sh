#!/usr/bin/env bash
set -euo pipefail

# End-to-end test using the system Racket install (no Nix).
# Installs the xgboost package with a native package built from this checkout,
# runs the unit tests and all CPU examples, then runs the CUDA examples (which
# should skip gracefully on a CPU-only build).

RACKET=$(command -v racket 2>/dev/null || true)
RACO=$(command -v raco 2>/dev/null || true)

if [ -z "$RACKET" ] || [ -z "$RACO" ]; then
  echo "Error: racket/raco not found on PATH" >&2
  exit 1
fi
echo "Using $("$RACKET" --version)"

cd "$(dirname "$0")/.."

scripts/install-checkout.sh

echo "--- raco test xgboost/ ---"
"$RACO" test xgboost/

echo "--- examples (literate scribble/lp2; runners + checks in xgboost/examples/test/) ---"
# The CUDA harnesses (24, 25) self-skip when no GPU is available.
"$RACO" test xgboost/examples/test/

echo "--- all done ---"
