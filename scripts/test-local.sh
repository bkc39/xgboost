#!/usr/bin/env bash
set -euo pipefail

# End-to-end test using the system Racket install (no Nix).
# Installs the xgboost package with a native package built from this checkout,
# runs the unit tests and the programs of the cookbook. The program for the GPU
# is not among them.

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

echo "--- all done ---"
