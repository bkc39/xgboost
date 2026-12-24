# Upstream's x86_64-linux wheel, the one the native package is made of.
{ stdenv, fetchurl, python3Packages, autoPatchelfHook }:
let
  pins = builtins.readFile ../scripts/release/pins.rktd;
  wheel = builtins.match
    ".*[(]url \"([^\"]+-manylinux2014_x86_64[.]whl)\"[)][[:space:]]+[(]sha256 \"([0-9a-f]+)\"[)].*"
    pins;
in
python3Packages.buildPythonPackage {
  pname = "xgboost";
  version = builtins.head (builtins.match "[(][(]version \"([^\"]+)\"[)].*" pins);
  format = "wheel";
  src = fetchurl {
    url = builtins.elemAt wheel 0;
    sha256 = builtins.elemAt wheel 1;
  };
  nativeBuildInputs = [ autoPatchelfHook ];
  buildInputs = [ stdenv.cc.cc.lib ];
  dependencies = [ python3Packages.numpy python3Packages.scipy ];
  pythonRemoveDeps = [ "nvidia-nccl-cu12" ];
  pythonImportsCheck = [ "xgboost" ];
}
