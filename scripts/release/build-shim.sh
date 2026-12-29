#!/usr/bin/env bash
#   scripts/release/build-shim.sh CPP HEADERS NATIVE-LIBS
# NATIVE-LIBS holds upstream's xgboost/lib; build.rkt runs this in the
# manylinux image on Linux and on the host on macOS.
set -euo pipefail

cpp=$1 headers=$2 libs=$3
sources=()
while IFS= read -r file; do sources+=("$file"); done < <(find "$cpp/src" -name '*.cpp' | LC_ALL=C sort)
flags=(-std=c++20 -O2 -fPIC -Wall "-I$cpp/include" "-I$cpp/src" "-I$headers"
       "${sources[@]}")

case $(uname -s) in
  Linux)
    strip --strip-unneeded "$libs/fallback/libstdc++.so.6"
    # An RPATH, not a RUNPATH: LD_LIBRARY_PATH must not swap in another libxgboost.
    c++ -shared "${flags[@]}" "$libs/xgboost/lib/libxgboost.so.3" -s -Wl,-z,defs -Wl,-soname,libxgbcompat.so \
      -Wl,--disable-new-dtags -Wl,-rpath,'$ORIGIN/xgboost/lib' \
      "-Wl,-rpath-link,$libs/xgboost_cpu.libs" -o "$libs/libxgbcompat.so"
    python=$(ls -d /opt/python/cp3*-cp3*/bin/python | tail -n 1)
    "$python" -c 'import ctypes, platform, sys
print("loaded under", *platform.libc_ver(), "with ABI version", ctypes.CDLL(sys.argv[1]).xgb_abi_version())' \
      "$libs/libxgbcompat.so" >&2
    ;;
  Darwin)
    c++ -dynamiclib "${flags[@]}" "$libs/xgboost/lib/libxgboost.3.dylib" -arch arm64 -mmacosx-version-min=12.0 -Wl,-S \
      -Wl,-install_name,@rpath/libxgbcompat.dylib \
      -Wl,-rpath,@loader_path/xgboost/lib -o "$libs/libxgbcompat.dylib"
    ;;
  *)
    echo "build-shim: no release build on $(uname -s)" >&2
    exit 1
    ;;
esac
c++ --version | head -n 1
