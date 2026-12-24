((version "3.0.5")
 (headers
  (url "https://files.pythonhosted.org/packages/7d/c0/561b88dabe82f45555dd2b68abd5d79f787d3e383436a6a54453d5deeb3f/xgboost-3.0.5.tar.gz")
  (sha256 "1a57a0d64a06b596992b664fe17dd1f9782138c6e35ad8fb6355e19a359fa50f")
  (size 1159729)
  (members ("xgboost-3.0.5/cpp_src/LICENSE" "licenses/XGBoost-LICENSE")))
 (platforms
  ("x86_64-linux"
   (image "quay.io/pypa/manylinux2014_x86_64@sha256:f3ba30ce0e39cd5ace96fe94e47cb9c4218e99eb1bb51610ae7a13554759d6cd")
   (downloads
    ((url "https://files.pythonhosted.org/packages/69/32/eb7e862179194c6440eab63f834a3de064d6340a8b873b5520ac035891db/xgboost-3.0.5-py3-none-manylinux2014_x86_64.whl")
     (sha256 "d7f57a04629b52bae91a80e6721b9cdd009b605827a9eca67953675292b4487e")
     (size 4906211)
     (members
      ("xgboost/lib/libxgboost.so" "native-libs/xgboost/lib/libxgboost.so")
      ("xgboost.libs/libgomp-a34b3233.so.1.0.0" "native-libs/xgboost.libs/libgomp-a34b3233.so.1.0.0")))
    ((url "https://conda.anaconda.org/conda-forge/linux-64/libstdcxx-16.2.0-h934c35e_8.conda")
     (sha256 "c5b1574a8f1a09ef5bd949726861969e096cd6196e28bb423776156c4dc2a399")
     (size 6616511)
     (members ("lib/libstdc++.so.6.0.36" "native-libs/fallback/libstdc++.so.6")))))
  ("aarch64-linux"
   (image "quay.io/pypa/manylinux2014_aarch64@sha256:9ca301a3e225feaec0fb59af402586a512dbf89d1c0db74984a7c9b60d20d1a0")
   (downloads
    ((url "https://files.pythonhosted.org/packages/66/68/e0e8285282ba81858d74d699cfee9e562a2a3cc7975f0fbd068b83aac559/xgboost-3.0.5-py3-none-manylinux2014_aarch64.whl")
     (sha256 "c580c82500ad566d927581381550561300492c0bc9c143b2e5be208d16f093d1")
     (size 4841604)
     (members
      ("xgboost/lib/libxgboost.so" "native-libs/xgboost/lib/libxgboost.so")
      ("xgboost.libs/libgomp-d22c30c5.so.1.0.0" "native-libs/xgboost.libs/libgomp-d22c30c5.so.1.0.0")))
    ((url "https://conda.anaconda.org/conda-forge/linux-aarch64/libstdcxx-16.2.0-hef695bb_8.conda")
     (sha256 "3ab1c1b2a6ad2f78de01ac978846fc61afb2c3c945dd7030b8a3d60d4f7213d1")
     (size 6245126)
     (members ("lib/libstdc++.so.6.0.36" "native-libs/fallback/libstdc++.so.6")))))
  ("aarch64-macosx"
   (image #f)
   (downloads
    ((url "https://files.pythonhosted.org/packages/28/c0/2c3e8a141180171aae913825bf5a200f37d1f7c598268cd8b6a219fb0eab/xgboost-3.0.5-py3-none-macosx_12_0_arm64.whl")
     (sha256 "40c324c329bf74f44571cdafb7aa7435366309d76ec14b3e16874862aeb14351")
     (size 2025998)
     (members ("xgboost/lib/libxgboost.dylib" "native-libs/xgboost/lib/libxgboost.dylib")))
    ((url "https://conda.anaconda.org/conda-forge/osx-arm64/llvm-openmp-21.1.8-hc225544_2.conda")
     (sha256 "74093c0f1169da8d16f1cf722062f388ad9bc9a5b0c3f43cdaf54763a2fa6a70")
     (size 286338)
     (members ("lib/libomp.dylib" "native-libs/libomp.dylib")
              ("info/licenses/openmp/LICENSE.TXT" "licenses/libomp-LICENSE")))))))
