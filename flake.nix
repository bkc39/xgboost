{
  description = "xgboost - Racket XGBoost bindings (scaffolding)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    # rkt-polars, the catalog package `polars` that core/input.rkt reads.
    # The sandboxed builds cannot reach the package catalog, so they install
    # it from this source, its native package from `polarsNative` below, and its
    # Racket dependencies from the flake's own fixed-output `racket-deps`, whose
    # hash rkt-polars maintains. Pinned to v0.5, the oldest version that
    # xgboost/info.rkt takes; AGENTS.md says how to move it, and what to do when
    # `racket-deps` stops matching.
    rkt-polars.url = "github:bkc39/rkt-polars/9c09c7b0824e2153420fc75ab8028668c86f6cf7";
    # The catalog package `datasets-core`, whose tables core/input.rkt reads,
    # from source for the same reason. It needs nothing but Racket.
    datasets = {
      url = "github:bkc39/datasets/15ce5eba7134847767b940df1f8cecd5c369637f";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, rkt-polars, datasets }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];

      # The native packages of polars' release, as the catalog has them. On a
      # system without one the flake builds the C++ library alone.
      polarsNativeVersion = "0.5";
      polarsNative = {
        x86_64-linux = {
          name = "polars-x86_64-linux";
          sha256 = "9c6aba4a272bc40a67ec1ec077a21ee7583a45fa15335de99d1720debe63c290";
        };
        aarch64-linux = {
          name = "polars-aarch64-linux";
          sha256 = "3f4a7084fd2b9e33b560bd049a57c352f84ca6346bdb7a186693f6ee324e68b9";
        };
        aarch64-darwin = {
          name = "polars-aarch64-macosx";
          sha256 = "d5f8ffd35530728bdc33624bbb83270008ecf4546d28ee65c6d535a17254b666";
        };
      };
      hasPolars = system: polarsNative ? ${system};
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
      version = "0.5.0";

      # Without a font, a plot in a build has no letters.
      fontsFor = pkgs: pkgs.makeFontsConf { fontDirectories = [ pkgs.dejavu_fonts ]; };

      # On a busy builder, XGBoost's threads, one per core, mostly spin.
      capOpenMP = "export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=passive";

      # Branch `fast` of bkc39/resyntax: upstream, faster, with --jobs, --cache and --make.
      resyntaxRev = "f6f1c61a90ca472bc95f2ffedf4d8a1f5477f951";
      resyntaxSource = "https://github.com/bkc39/resyntax.git#${resyntaxRev}";
    in
    {
      packages = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          xgboost = pkgs.callPackage ./nix/xgboost.nix { };

          cpp = pkgs.stdenv.mkDerivation {
            pname = "xgboost-cpp";
            inherit version;
            src = ./cpp;

            nativeBuildInputs = [
              pkgs.cmake
              pkgs.clang-tools
              pkgs.ninja
            ];

            buildInputs = [
              xgboost
              pkgs.gtest
            ];

            cmakeFlags = [
              "-DBUILD_TESTING=ON"
              "-DCMAKE_CXX_STANDARD=20"
            ];

            doCheck = true;
            checkPhase = ''
              runHook preCheck
              ${capOpenMP}
              ctest --output-on-failure
              runHook postCheck
            '';
          };

          cpp-format = pkgs.stdenv.mkDerivation {
            pname = "xgboost-cpp-format";
            inherit version;
            src = ./cpp;

            nativeBuildInputs = [
              pkgs.cmake
              pkgs.clang-tools
              pkgs.ninja
            ];

            buildInputs = [
              xgboost
              pkgs.gtest
            ];

            cmakeFlags = [
              "-DBUILD_TESTING=ON"
              "-DCMAKE_CXX_STANDARD=20"
            ];

            buildPhase = ''
              runHook preBuild
              cmake --build . --target format-check
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              touch $out
              runHook postInstall
            '';
          };

          cpp-tidy = pkgs.stdenv.mkDerivation {
            pname = "xgboost-cpp-tidy";
            inherit version;
            src = ./cpp;

            nativeBuildInputs = [
              pkgs.cmake
              pkgs.clang-tools
              pkgs.ninja
            ];

            buildInputs = [
              xgboost
              pkgs.gtest
            ];

            cmakeFlags = [
              "-DBUILD_TESTING=ON"
              "-DCMAKE_CXX_STANDARD=20"
            ];

            buildPhase = ''
              runHook preBuild
              cmake --build . --target tidy
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              touch $out
              runHook postInstall
            '';
          };

          cpp-line-count = pkgs.stdenv.mkDerivation {
            pname = "xgboost-cpp-line-count";
            inherit version;
            src = ./cpp;

            dontConfigure = true;
            dontBuild = true;

            installPhase = ''
              runHook preInstall
              failed=0
              while IFS= read -r file; do
                lines=$(wc -l < "$file")
                if [ "$lines" -gt 500 ]; then
                  echo "ERROR: $file has $lines lines; limit is 500" >&2
                  failed=1
                fi
              done < <(find . -type f \( -name '*.c' -o -name '*.h' -o -name '*.hpp' -o -name '*.cpp' \))
              if [ "$failed" -ne 0 ]; then
                exit 1
              fi
              touch $out
              runHook postInstall
            '';
          };

          polarsNativeName = polarsNative.${system}.name;
          polarsNativeZip = pkgs.fetchurl {
            url = "https://github.com/bkc39/rkt-polars/releases/download/"
              + "v${polarsNativeVersion}/${polarsNativeName}.zip";
            inherit (polarsNative.${system}) sha256;
          };

          installRacketPackages = ''
              export PLTUSERHOME=$TMPDIR/racket-home
              export XGBOOST_NATIVE_LIB_PATH=${cpp}
              mkdir -p $PLTUSERHOME

              # polars' Racket dependencies (gregor, threading, tzdata, ...)
              # come from rkt-polars' fixed-output `racket-deps`, its native
              # package from the release, polars itself from the pinned source,
              # so xgboost's `--deps fail` install is satisfied offline.
              raco pkg install --batch --no-setup --copy --no-docs --scope user \
                ${rkt-polars.packages.${system}.racket-deps}/*/
              raco pkg install --batch --deps fail --no-setup --no-docs --scope user \
                --name ${polarsNativeName} --type file ${polarsNativeZip}
              cp -r ${rkt-polars}/polars $TMPDIR/polars
              chmod -R u+w $TMPDIR/polars
              raco pkg install --batch --deps fail --no-setup --copy --no-docs --scope user \
                --name polars $TMPDIR/polars
              raco pkg install --batch --deps fail --no-setup --copy --no-docs --scope user \
                --name datasets-core ${datasets}/datasets-core

              ${pkgs.lib.optionalString pkgs.stdenv.isDarwin ''
                # nixpkgs' Racket calls Apple silicon aarch64-darwin, for which
                # polars finds no native package. With this set, its pre-install
                # copies the library into polars itself.
                mkdir -p $TMPDIR/polars-compat/lib
                native=$(racket -e '(display (collection-path "${polarsNativeName}"))')
                cp "$native"/native-libs/libcompat.* $TMPDIR/polars-compat/lib/
                export RKT_POLARS_COMPAT_LIB_PATH=$TMPDIR/polars-compat
              ''}

              # Pre-populate native-libs/ so define-runtime-path works during testing
              mkdir -p ./xgboost/native-libs
              cp ${cpp}/lib/libxgbcompat.* ./xgboost/native-libs/

              # The native packages are this checkout's, without binaries: the
              # tests load XGBOOST_NATIVE_LIB_PATH's.
              raco pkg install --batch --no-setup --copy --scope user ./native/xgboost-*
              raco pkg install --batch --deps fail --no-setup --copy --scope user \
                --name xgboost ./xgboost

              # Compile xgboost, polars, datasets-core, and tzdata (installed above as sources
              # only). Setting up polars fires its pre-install; tzdata must be set up so its
              # committed zoneinfo collection is resolvable (gregor/tzinfo need
              # it at load time, and the sandbox has no /usr/share/zoneinfo).
              # gregor/tzinfo/cldr-* compile on first use.
              raco setup --no-docs --pkgs xgboost polars datasets-core tzdata
          '';

          racket = pkgs.stdenv.mkDerivation {
            pname = "xgboost";
            inherit version;
            src = ./.;

            nativeBuildInputs = [ pkgs.racket pkgs.makeWrapper ];
            buildInputs = [ cpp ];
            FONTCONFIG_FILE = fontsFor pkgs;

            buildPhase = ''
              runHook preBuild

              ${installRacketPackages}

              runHook postBuild
            '';

            doCheck = true;
            checkPhase = ''
              runHook preCheck
              ${capOpenMP}
              raco test ./xgboost/
              runHook postCheck
            '';

            installPhase = ''
              runHook preInstall

              mkdir -p $out/share $out/bin
              cp -r $PLTUSERHOME $out/share/racket-home

              makeWrapper ${pkgs.racket}/bin/racket $out/bin/xgboost \
                --set PLTUSERHOME $out/share/racket-home \
                --add-flags "-l xgboost"

              runHook postInstall
            '';
          };

          docs = pkgs.stdenv.mkDerivation {
            pname = "xgboost-docs";
            inherit version;
            src = ./.;

            nativeBuildInputs = [ pkgs.racket ];
            buildInputs = [ cpp ];
            FONTCONFIG_FILE = fontsFor pkgs;

            buildPhase = ''
              runHook preBuild
              ${installRacketPackages}
              raco setup -j 2 --pkgs polars datasets-core threading-doc
              bash scripts/docs-gate.sh
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              cp -r "$(racket -e '(display (collection-path "xgboost"))')/doc/xgboost" $out
              runHook postInstall
            '';
          };

          racketReview = pkgs.callPackage ./nix/racket-review.nix { };

          review = pkgs.runCommand "xgboost-review" { nativeBuildInputs = [ racketReview ]; } ''
            export HOME=$TMPDIR
            cd ${./.}
            bash scripts/review-gate.sh
            touch $out
          '';

          no-emails = pkgs.runCommand "xgboost-no-emails" { } ''
            if grep -rnIE '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z][A-Za-z.]+' ${./.}; then
              echo "Email addresses in tracked files; use the handle instead." >&2
              exit 1
            fi
            touch $out
          '';

          python-fixtures = pkgs.writeShellApplication {
            name = "python-fixtures";
            runtimeInputs = [
              (pkgs.python3.withPackages (ps: [
                (pkgs.callPackage ./nix/python-xgboost.nix { })
                ps.matplotlib
                ps.pandas
                ps.scikit-learn
              ]))
            ];
            text = ''
              export OMP_NUM_THREADS=1
              exec python3 scripts/fixtures/generate.py "$@"
            '';
          };

          copy-native-libs = pkgs.writeShellApplication {
            name = "copy-native-libs";
            runtimeInputs = [ pkgs.patchelf ];
            text = ''
              DEST="$(pwd)/xgboost/native-libs"
              mkdir -p "$DEST"
              cp -v --no-preserve=mode ${cpp}/lib/libxgbcompat.* "$DEST/"
              cp -v --no-preserve=mode ${xgboost}/lib/lib*.so.* "$DEST/"
              patchelf --set-rpath "\$ORIGIN" "$DEST/libxgbcompat.so"
              echo "Native libraries copied to $DEST"
              ls -la "$DEST"
            '';
          };

          hasCuda = system == "x86_64-linux";
          cpp-cuda = pkgs.stdenv.mkDerivation {
            pname = "xgboost-cpp-cuda";
            inherit version;
            src = ./cpp;
            nativeBuildInputs = [ pkgs.cmake pkgs.ninja ];
            buildInputs = [ (xgboost.override { cuda = true; }) pkgs.gtest ];
            cmakeFlags = [ "-DBUILD_TESTING=ON" "-DCMAKE_CXX_STANDARD=20" ];
            doCheck = true;
            checkPhase = ''
              runHook preCheck
              ${capOpenMP}
              ctest --output-on-failure
              runHook postCheck
            '';
          };
        in
        {
          default = if hasPolars system then racket else cpp;
          inherit cpp cpp-format cpp-line-count cpp-tidy copy-native-libs no-emails review;
          racket-review = racketReview;
        } // nixpkgs.lib.optionalAttrs (hasPolars system) {
          inherit docs racket;
        } // nixpkgs.lib.optionalAttrs hasCuda {
          inherit cpp-cuda;
        } // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") {
          inherit python-fixtures;
        });

      apps = forAllSystems (system: {
        copy-native-libs = {
          type = "app";
          program = "${self.packages.${system}.copy-native-libs}/bin/copy-native-libs";
        };
      });

      checks = forAllSystems (system: {
        inherit (self.packages.${system}) cpp cpp-format cpp-line-count cpp-tidy no-emails review;
      } // nixpkgs.lib.optionalAttrs (hasPolars system) {
        inherit (self.packages.${system}) docs racket;
      });

      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          cpp = self.packages.${system}.cpp;
          hasCuda = system == "x86_64-linux";
          cpp-cuda = self.packages.${system}.cpp-cuda;
        in
        {
          default = pkgs.mkShell {
            buildInputs = [
              pkgs.cmake
              pkgs.clang-tools
              pkgs.gtest
              pkgs.ninja
              pkgs.racket
              (pkgs.callPackage ./nix/xgboost.nix { })
              pkgs.stdenv.cc
              self.packages.${system}.racket-review
            ];

            shellHook = ''
              export XGBOOST_NATIVE_LIB_PATH="${cpp}"
              export PLTUSERHOME="$PWD/.racket-user"
              unset PLTADDONDIR  # racket would prefer it, and change the user's own packages
              _rkt_ver=$(racket --version 2>&1 | grep -oP 'v\d+\.\d+' | tr -d 'v' | tr '.' '-')
              deps_stamp="$PLTUSERHOME/.deps-installed-''${_rkt_ver}-${resyntaxRev}-polars-0.5-datasets-threading-docs-native"
              if [ ! -f "$deps_stamp" ]; then
                echo "Installing Racket package (link mode, Racket ''${_rkt_ver})..."
                mkdir -p "$PLTUSERHOME"
                mkdir -p ./xgboost/native-libs
                cp ${cpp}/lib/libxgbcompat.* ./xgboost/native-libs/ 2>/dev/null || true
                raco pkg install --batch --no-setup --link --scope user --skip-installed \
                  "$PWD"/native/xgboost-*
                raco pkg install --batch --auto --no-setup --scope user --skip-installed \
                  datasets-core
                raco pkg install --batch --auto --no-setup --link --scope user --skip-installed \
                  --name xgboost "$PWD/xgboost"
                # --skip-installed keeps the older polars of a shell made before.
                polars_updated=
                raco pkg update --batch --auto --no-setup --scope user polars \
                  && polars_updated=yes
                raco setup -j 2 --no-docs --pkgs xgboost
                raco setup -j 2 --pkgs polars datasets-core threading-doc
                echo "Installing the pinned Resyntax..."
                # No --no-setup here: let `raco pkg install` run its own setup,
                # which is scoped to the new user-scope packages.  A bare
                # `raco setup` would instead try to recompile the read-only
                # nix-store collections and fail with permission errors.
                raco pkg install --batch --auto --scope user --skip-installed \
                  "${resyntaxSource}"
                raco pkg update --batch --auto --scope user "${resyntaxSource}" \
                  && [ -n "$polars_updated" ] && touch "$deps_stamp"
                echo "Done. Gates: see .racket-dev.rktd (raco-review is the pinned raco review)."
              fi
              # Expose user-scope Racket launchers (e.g. `resyntax`) on PATH.
              export PATH="$(racket -e '(require setup/dirs)(display (path->string (find-user-console-bin-dir)))'):$PATH"
            '';
          };
        } // nixpkgs.lib.optionalAttrs hasCuda {
          cuda = pkgs.mkShell {
            buildInputs = [
              pkgs.cmake
              pkgs.clang-tools
              pkgs.gtest
              pkgs.ninja
              pkgs.racket
              (pkgs.callPackage ./nix/xgboost.nix { cuda = true; })
              pkgs.stdenv.cc
            ];

            shellHook = ''
              export XGBOOST_NATIVE_LIB_PATH="${cpp-cuda}"
              export PLTUSERHOME="$PWD/.racket-user-cuda"
              unset PLTADDONDIR  # racket would prefer it, and change the user's own packages
              # Expose host NVIDIA driver libs (libcuda.so etc.) without
              # overriding Nix-packaged glibc. We symlink only the NVIDIA/CUDA
              # files into a temp dir so the full system lib dir isn't on the path.
              export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              if [ -d /usr/lib/x86_64-linux-gnu ]; then
                _nvidia_stub=$(mktemp -d)
                ln -sf /usr/lib/x86_64-linux-gnu/libcuda.so* "$_nvidia_stub/" 2>/dev/null || true
                ln -sf /usr/lib/x86_64-linux-gnu/libnvidia*.so* "$_nvidia_stub/" 2>/dev/null || true
                export LD_LIBRARY_PATH="$_nvidia_stub:$LD_LIBRARY_PATH"
                unset _nvidia_stub
              fi
              _rkt_ver=$(racket --version 2>&1 | grep -oP 'v\d+\.\d+' | tr -d 'v' | tr '.' '-')
              deps_stamp="$PLTUSERHOME/.deps-installed-''${_rkt_ver}-polars-0.5-datasets-native"
              if [ ! -f "$deps_stamp" ]; then
                echo "Installing Racket package (link mode, CUDA build, Racket ''${_rkt_ver})..."
                mkdir -p "$PLTUSERHOME"
                mkdir -p ./xgboost/native-libs
                cp ${cpp-cuda}/lib/libxgbcompat.* ./xgboost/native-libs/ 2>/dev/null || true
                raco pkg install --batch --no-setup --link --scope user --skip-installed \
                  "$PWD"/native/xgboost-*
                raco pkg install --batch --auto --no-setup --scope user --skip-installed \
                  datasets-core
                raco pkg install --batch --auto --no-setup --link --scope user --skip-installed \
                  --name xgboost "$PWD/xgboost"
                # --skip-installed keeps the older polars of a shell made before.
                polars_updated=
                raco pkg update --batch --auto --no-setup --scope user polars \
                  && polars_updated=yes
                raco setup -j 2 --no-docs --pkgs xgboost
                [ -n "$polars_updated" ] && touch "$deps_stamp"
                echo "Done. Run: raco test xgboost/examples/test/24-cuda-regression.rkt"
              fi
            '';
          };
        });
    };
}
