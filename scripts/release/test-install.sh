#!/usr/bin/env bash
#   scripts/release/test-install.sh DIST
# Installs xgboost and this platform's DIST/xgboost-*.zip from a file://
# catalog, trains a model, and checks what a tampered and a missing native
# package say. Needs racket on PATH; no nix.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dist=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset LD_LIBRARY_PATH XGBOOST_NATIVE_LIB_PATH
export PLTUSERHOME=$work/user OMP_NUM_THREADS=2

native=xgboost-$(racket -e '(display (regexp-replace #rx"-natipkg$" (path->string (system-library-subpath #f)) ""))')

expect_failure() {
  local message=$1 log=$work/failure.log
  shift
  if "$@" >"$log" 2>&1; then
    cat "$log"
    echo "test-install: succeeded, but should say: $message" >&2
    exit 1
  fi
  grep -F -A4 "$message" "$log" || { cat "$log"; exit 1; }
}

cp -R "$here/../../xgboost" "$work/xgboost"
rm -rf "$work/xgboost/native-libs" "$work/xgboost/doc"
find "$work/xgboost" -name compiled -type d -prune -exec rm -rf {} +
raco pkg create --format zip --dest "$work" "$work/xgboost"
racket "$here/catalog.rkt" "$work/catalog" "$work/xgboost.zip" "$dist/$native.zip"
defaults=()
while IFS= read -r catalog; do defaults+=("$catalog"); done < <(raco pkg config catalogs)
raco pkg config --set --scope user catalogs "file://$work/catalog" "${defaults[@]}"

echo "--- install from file://$work/catalog"
raco pkg install --batch --auto --no-docs --scope user xgboost
raco pkg show --all --scope user | grep -E '^ *xgboost'
racket "$here/train.rkt"

echo "--- a tampered native package"
lib=$(racket -e "(display (dynamic-require '$native 'native-libs-dir))")/xgboost/lib
printf x >>"$(ls "$lib"/libxgboost.*)"
expect_failure "the package $native does not match its manifest" raco setup --no-docs --pkgs xgboost

echo "--- a missing native package"
raco pkg remove --batch --force --no-setup --scope user "$native"
raco setup --no-docs --pkgs xgboost >"$work/setup.log" 2>&1 || { cat "$work/setup.log"; exit 1; }
grep -F "the package $native is missing" "$work/setup.log"
expect_failure "the package $native is missing" racket "$here/train.rkt"
echo "test-install: passed"
