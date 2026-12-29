# Upstream's own library, from the wheels that the native packages and the CUDA 12
# library are made of, with the headers of the pinned sdist and a CMake config.
{ lib, stdenv, fetchurl, unzip, autoPatchelfHook, fixDarwinDylibNames, cuda ? false }:
let
  pins = builtins.readFile ../scripts/release/pins.rktd;
  cudaPins = builtins.readFile ../xgboost/private/cuda-12-wheel.rktd;
  version = builtins.head (builtins.match "[(][(]version \"([^\"]+)\"[)].*" pins);

  pinned = pins: suffix:
    let
      found = builtins.match
        ".*[(]url \"([^\"]+-${lib.escapeRegex version}${suffix})\"[)][[:space:]]+[(]sha256 \"([0-9a-f]+)\"[)].*"
        pins;
    in
    fetchurl {
      url = builtins.elemAt found 0;
      sha256 = builtins.elemAt found 1;
    };

  wheels = {
    x86_64-linux = pinned pins "-py3-none-manylinux_2_28_x86_64[.]whl";
    aarch64-linux = pinned pins "-py3-none-manylinux_2_28_aarch64[.]whl";
    aarch64-darwin = pinned pins "-py3-none-macosx_12_0_arm64[.]whl";
    # No native package holds this one, so pins.rktd does not have it.
    x86_64-darwin = pinned ''
      (url "https://files.pythonhosted.org/packages/59/c2/44f8e5bbe9cda95ff18526fece6563f215d7bc843b757fa3f2fb77ba4b2b/xgboost-3.5.0-py3-none-macosx_10_15_x86_64.whl")
      (sha256 "b5140d060cfcf4a4bddbc26675f561473c7763eb6cd7c57bb1bc27549804e750")
    '' "-py3-none-macosx_10_15_x86_64[.]whl";
  };

  library = if stdenv.isDarwin then "libxgboost.3.dylib" else "libxgboost.so.3";
in
stdenv.mkDerivation {
  pname = if cuda then "xgboost-cu12" else "xgboost";
  inherit version;
  src = pinned pins "[.]tar[.]gz";
  wheel =
    if cuda
    then pinned cudaPins "-py3-none-manylinux_2_28_x86_64[.]whl"
    else wheels.${stdenv.hostPlatform.system};

  nativeBuildInputs = [ unzip ]
    ++ lib.optional stdenv.isLinux autoPatchelfHook
    ++ lib.optional stdenv.isDarwin fixDarwinDylibNames;
  buildInputs = lib.optional stdenv.isLinux stdenv.cc.cc.lib;

  dontConfigure = true;
  dontBuild = true;
  dontStrip = true;

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib/cmake/xgboost
    cp -r cpp_src/include $out/include
    unzip -q $wheel -d wheel
    cp wheel/xgboost/lib/libxgboost.* $out/lib/${library}
    ${lib.optionalString stdenv.isLinux "cp wheel/xgboost_*.libs/* $out/lib/"}
    ln -s ${library} $out/lib/libxgboost${stdenv.hostPlatform.extensions.sharedLibrary}
    cat > $out/lib/cmake/xgboost/xgboost-config.cmake <<EOF
    add_library(xgboost::xgboost SHARED IMPORTED)
    set_target_properties(xgboost::xgboost PROPERTIES
      IMPORTED_LOCATION "$out/lib/${library}"
      INTERFACE_INCLUDE_DIRECTORIES "$out/include")
    EOF
    runHook postInstall
  '';
}
