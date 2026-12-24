#!/usr/bin/env bash
#   scripts/install-checkout.sh
# Installs xgboost from this checkout into the racket on PATH, with a native
# package built from it too, as neither the CI nor a contributor may have one
# from the catalog that matches the sources. Needs docker on Linux; no nix.
set -euo pipefail

cd "$(dirname "$0")/.."
unset XGBOOST_NATIVE_LIB_PATH
dist=$(mktemp -d)
trap 'rm -rf "$dist"' EXIT

echo "--- cleaning compiled bytecode, staged libraries and previous installs ---"
find xgboost -name compiled -type d -prune -exec rm -rf {} +
rm -rf xgboost/native-libs/lib* xgboost/native-libs/xgboost* xgboost/native-libs/fallback
for package in xgboost native/xgboost-*; do
  raco pkg remove --no-setup "${package##*/}" 2>/dev/null || true
done

echo "--- building the native package ---"
raco pkg install --batch --auto --skip-installed threading-lib
racket scripts/release/build.rkt "$dist"

echo "--- installing it, then xgboost ---"
raco pkg install --batch "$dist"/xgboost-*.zip
# --auto installs the catalog dependencies (polars, datasets-core) without
# asking, as the catalog's build host does.
raco pkg install --batch --auto --name xgboost ./xgboost
