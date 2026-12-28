#!/usr/bin/env bash
#   scripts/release/test-install.sh DIST
# Installs xgboost and this platform's DIST/xgboost-*.zip from a file://
# catalog, trains a model, there and in a distributed program, and checks what
# a missing native package says. On x86_64 Linux it also downloads the CUDA
# library, which trains on the CPU where there is no GPU. Needs racket and
# threading-lib, and docker on Linux; no nix.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dist=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset LD_LIBRARY_PATH XGBOOST_NATIVE_LIB_PATH XGBOOST_DEVICE
export OMP_NUM_THREADS=2
bare_image=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

native=xgboost-$(racket -l racket/base -t "$here/../../xgboost/private/native-platform.rkt" -e '(display (current-native-platform))')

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
export PLTUSERHOME=$work/user
defaults=()
while IFS= read -r catalog; do defaults+=("$catalog"); done < <(raco pkg config catalogs)
raco pkg config --set --scope user catalogs "file://$work/catalog" "${defaults[@]}"

echo "--- install from file://$work/catalog"
raco pkg install --batch --auto --no-docs --scope user xgboost
raco pkg show --all --scope user | grep -E '^ *xgboost'
racket "$here/train.rkt"

if [ "$native" = xgboost-x86_64-linux ]; then
  echo "--- a CUDA library that does not load"
  racket "$here/false-cuda-library.rkt"
  racket "$here/train.rkt" cpu 2>"$work/fallback.log"
  grep "^xgboost: using the CPU library, because the CUDA one would not load" "$work/fallback.log"

  echo "--- the CUDA library, downloaded in its place"
  XGBOOST_DEVICE=cuda raco setup --no-docs --pkgs xgboost >"$work/setup.log"
  grep "^xgboost: downloading" "$work/setup.log"
  racket -l- xgboost/fetch-cuda | tee "$work/fetch.log"
  if grep "downloading" "$work/fetch.log"; then exit 1; fi
  racket "$here/train.rkt" cuda
  XGBOOST_DEVICE=cpu racket "$here/train.rkt" cpu
fi

if [ "$native" = xgboost-aarch64-macosx ]; then
  echo "--- the libomp it loads"
  DYLD_PRINT_LIBRARIES=1 racket "$here/train.rkt" cpu >"$work/dyld.log" 2>&1
  grep "/libomp[.]dylib$" "$work/dyld.log"
  # Upstream's rpath puts Homebrew's first.
  if [ ! -e /opt/homebrew/opt/libomp ]; then
    grep "/$native/native-libs/libomp[.]dylib$" "$work/dyld.log"
  fi
fi

echo "--- a distributed program"
raco exe -o "$work/train" "$here/train.rkt"
raco distribute "$work/bundle" "$work/train"
rm "$work/train"
# The program carries xgboost's library, but polars does not let it carry its own.
mkdir "$work/polars"
cp -RL "$(racket -e "(display (dynamic-require 'polars-${native#xgboost-} 'native-libs-dir))")" "$work/polars/lib"
export RKT_POLARS_COMPAT_LIB_PATH=$work/polars

echo "--- a missing native package"
raco pkg remove --batch --force --no-setup --scope user "$native"
raco setup --no-docs --pkgs xgboost >"$work/setup.log" 2>&1 || { cat "$work/setup.log"; exit 1; }
grep -F "the package $native is missing" "$work/setup.log"
expect_failure "the package $native is missing" racket "$here/train.rkt"
"$work/bundle/bin/train" cpu

if [ "$(uname -s)" = Linux ]; then
  echo "--- a system without libstdc++"
  mounts=(-v "$work:$work:ro" -v /usr/share/zoneinfo:/usr/share/zoneinfo:ro)
  case $(readlink -f "$(command -v racket)") in /nix/*) mounts+=(-v /nix/store:/nix/store:ro) ;; esac
  # shellcheck disable=SC2016
  docker run --rm "${mounts[@]}" -e OMP_NUM_THREADS -e RKT_POLARS_COMPAT_LIB_PATH "$bare_image" \
    bash -ec 'rm /usr/lib/*/libstdc++.so.*; ldconfig; "$1" cpu' - "$work/bundle/bin/train" \
    | tee "$work/bare.log"
  grep -E '^libstdc\+\+: \([^ ]*/fallback/libstdc\+\+\.so\.6\)$' "$work/bare.log"
fi

echo "--- an override that is not there"
XGBOOST_NATIVE_LIB_PATH=$work/elsewhere expect_failure "not where XGBOOST_NATIVE_LIB_PATH points" \
  "$work/bundle/bin/train"
echo "test-install: passed"
