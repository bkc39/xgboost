# raco review (Bogdanp/racket-review), pinned by commit, as `raco-review`.
# To bump: new rev, hash "", build .#racket-review, paste Nix's hash.
{ stdenvNoCC, fetchFromGitHub, makeWrapper, racket }:

let
  review = fetchFromGitHub {
    owner = "Bogdanp";
    repo = "racket-review";
    rev = "ecb1968f12b485b5387f66bbd9220f191d136d84";
    hash = "sha256-odbHFCxRHvLDrt+j/3qqIbeyK3lscxqSfcSt6xh0Vl4=";
  };
in
stdenvNoCC.mkDerivation {
  name = "racket-review";
  dontUnpack = true;
  nativeBuildInputs = [ racket makeWrapper ];
  buildPhase = ''
    runHook preBuild
    export HOME=$TMPDIR/home
    export PLTUSERHOME=$out/share/racket-home
    mkdir -p "$PLTUSERHOME"
    cp -r ${review} review && chmod -R u+w review
    raco pkg install --batch --copy --no-docs --deps fail --scope user --name review ./review
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    makeWrapper ${racket}/bin/raco $out/bin/raco-review \
      --set PLTUSERHOME $out/share/racket-home --add-flags review
    runHook postInstall
  '';
}
