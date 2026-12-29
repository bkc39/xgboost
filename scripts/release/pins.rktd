((version "3.5.0")
 (headers
  (url "https://files.pythonhosted.org/packages/ee/a7/31e483896066edb329d87df74b8e6319dce74d6fd9fc7455079fa0337d2e/xgboost-3.5.0.tar.gz")
  (sha256 "fe9fc8385e1857db2aa06c80f5f572295cabed4bf4f8d3ed2bb7b04cc3731926")
  (size 1238588)
  (members ("xgboost-3.5.0/cpp_src/LICENSE" "licenses/XGBoost-LICENSE")))
 (platforms
  ("x86_64-linux"
   (image "quay.io/pypa/manylinux_2_28_x86_64@sha256:277f0f39fe27975b3e40beaab66f459089f574bd0429b84baa319052a9fada8a")
   (downloads
    ((url "https://files.pythonhosted.org/packages/77/db/71705804d9016b3473da2e9f14c1d5a0250eae0552f36456ec9304a78b37/xgboost_cpu-3.5.0-py3-none-manylinux_2_28_x86_64.whl")
     (sha256 "fcaa969283cfc268d3fb31f98cb3507591c112362757b73d7ee7c1b82046f32a")
     (size 6278049)
     (members
      ("xgboost/lib/libxgboost.so" "native-libs/xgboost/lib/libxgboost.so.3")
      ("xgboost_cpu.libs/libgomp-cb35b7ff.so.1.0.0" "native-libs/xgboost_cpu.libs/libgomp-cb35b7ff.so.1.0.0")))
    ((url "https://conda.anaconda.org/conda-forge/linux-64/libstdcxx-16.2.0-h934c35e_8.conda")
     (sha256 "c5b1574a8f1a09ef5bd949726861969e096cd6196e28bb423776156c4dc2a399")
     (size 6616511)
     (members ("lib/libstdc++.so.6.0.36" "native-libs/fallback/libstdc++.so.6")))))
  ("aarch64-linux"
   (image "quay.io/pypa/manylinux_2_28_aarch64@sha256:26d6f1dc5123defd732bff3c3684b6b641176f73f1fedd14bf232193169de671")
   (downloads
    ((url "https://files.pythonhosted.org/packages/43/0a/b33683846ffac17c44fc5c8447259011125ec77ced1639a381d82ca27fa5/xgboost_cpu-3.5.0-py3-none-manylinux_2_28_aarch64.whl")
     (sha256 "73097003b8b546057d9f0f43f82e51b0d9b65b47c533ddc5027e33f2b40fa9aa")
     (size 5567744)
     (members
      ("xgboost/lib/libxgboost.so" "native-libs/xgboost/lib/libxgboost.so.3")
      ("xgboost_cpu.libs/libgomp-7e699317.so.1.0.0" "native-libs/xgboost_cpu.libs/libgomp-7e699317.so.1.0.0")))
    ((url "https://conda.anaconda.org/conda-forge/linux-aarch64/libstdcxx-16.2.0-hef695bb_8.conda")
     (sha256 "3ab1c1b2a6ad2f78de01ac978846fc61afb2c3c945dd7030b8a3d60d4f7213d1")
     (size 6245126)
     (members ("lib/libstdc++.so.6.0.36" "native-libs/fallback/libstdc++.so.6")))))
  ("aarch64-macosx"
   (image #f)
   (downloads
    ((url "https://files.pythonhosted.org/packages/d2/19/c2f9109e22012de683e5f037a5f0d334318726a012bc12445241a7165c4c/xgboost-3.5.0-py3-none-macosx_12_0_arm64.whl")
     (sha256 "fa76c40f60e556581e9494dd7a4d87532a88493adee7699176d8991bd3b4c977")
     (size 2648116)
     (members ("xgboost/lib/libxgboost.dylib" "native-libs/xgboost/lib/libxgboost.3.dylib")))))))
