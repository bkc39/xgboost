#!/usr/bin/env bash
#   scripts/test-gates.sh    (in the dev shell)
set -euo pipefail

gates=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failures=0

expect() {
  local want=$1 name=$2 log=$scratch/$2.log
  shift 2
  local rc=0
  "$@" >"$log" 2>&1 || rc=$?
  if { [ "$want" = pass ] && [ "$rc" -eq 0 ]; } || { [ "$want" = fail ] && [ "$rc" -ne 0 ]; }; then
    echo "ok: $name"
  else
    echo "FAILED: $name should $want, exited $rc:"
    tail -n 20 "$log"
    failures=$((failures + 1))
  fi
}

git_() {
  git -c user.name=gate-test -c user.email=gate-test -c init.defaultBranch=base \
      -c commit.gpgsign=false "$@"
}

clean='#lang racket/base
(provide f)
(define (f x) x)
'
flagged='#lang racket/base
(provide f)
(define f (lambda (x) x))
'

resyntax_repo() {
  local repo=$scratch/$1
  mkdir -p "$repo" && cd "$repo"
  git_ init -q
}

resyntax_gate() {
  (cd "$1" && CI=1 RESYNTAX_JOBS=1 bash "$gates/resyntax-gate.sh" base)
}

resyntax_repo renamed
printf '%s' "$flagged" > old.rkt
git_ add -A && git_ commit -qm base
git_ checkout -qb topic
git_ mv old.rkt new.rkt
printf '%s(define g 1)\n' "$flagged" > new.rkt
git_ commit -qam rename
expect fail resyntax-renamed-and-edited resyntax_gate "$scratch/renamed"

resyntax_repo moved-base
printf '%s' "$flagged" > old.rkt
git_ add -A && git_ commit -qm base
git_ checkout -qb topic
echo '#lang racket/base' > other.rkt
git_ add -A && git_ commit -qm topic
git_ checkout -q base
printf '%s' "$clean" > old.rkt
git_ commit -qam fix
git_ checkout -q topic
expect pass resyntax-untouched-file-fixed-on-base resyntax_gate "$scratch/moved-base"

review_gate() {
  local repo=$scratch/review-$1
  mkdir -p "$repo/bin" "$repo/xgboost/${3%/*}"
  printf '#lang racket/base\n' > "$repo/xgboost/$3"
  printf '#!/usr/bin/env bash\n%s\n' "$2" > "$repo/bin/raco-review"
  chmod +x "$repo/bin/raco-review"
  (cd "$repo" && PATH="$repo/bin:$PATH" bash "$gates/review-gate.sh")
}

expect fail review-killed review_gate killed 'exit 137' examples/01-x.rkt
expect pass review-clean review_gate clean 'exit 0' examples/01-x.rkt
unused="echo \"\$1:3:9:warning:identifier 'y' is never used\"; exit 1"
expect fail review-unused-in-program review_gate program "$unused" examples/01-x.rkt
expect fail review-unused-in-companion review_gate companion "$unused" examples/test/01-x.rkt
expect fail review-unused-in-library review_gate library "$unused" 01-x.rkt
expect fail review-other-finding review_gate other \
  "echo \"\$1:3:9:warning:identifier 'y' shadows an earlier binding\"; exit 1" \
  examples/01-x.rkt

# racket is the real one, which chooses the directory that raco would change.
mkdir -p "$scratch/dev/bin"
cat > "$scratch/dev/bin/raco" <<'STUB'
#!/usr/bin/env bash
racket -l racket/base -l racket/file -e '
  (define changed (build-path (find-system-path (quote addon-dir)) "changed"))
  (make-parent-directory* changed)
  (display-to-file "" changed #:exists (quote truncate))'
[ "$1 $2 ${*: -1}" != "$FAILING_RACO" ]
STUB
chmod +x "$scratch/dev/bin/raco"

dev_shell_hook() {
  local dir=$scratch/dev/$1
  mkdir -p "$dir/addon"
  (cd "$dir" && PATH="$scratch/dev/bin:$PATH" TMPDIR=$scratch PLTADDONDIR=$dir/addon \
     FAILING_RACO=$2 bash -c "$hook")
}

stamps() { find "$scratch/dev/$1" -name '.deps-installed-*' | wc -l; }

dev_shell_leaves_addon_dir() {
  dev_shell_hook "$1-ready" none &&
    [ "$(stamps "$1-ready")" -eq 1 ] && [ -z "$(ls -A "$scratch/dev/$1-ready/addon")" ]
}

dev_shell_tries_polars_again() {
  dev_shell_hook "$1-old" "pkg update polars" && [ "$(stamps "$1-old")" -eq 0 ]
}

system=$(nix eval --impure --raw --expr builtins.currentSystem)
for shell in $(nix eval --raw "$gates/..#devShells.$system" \
                 --apply 'shells: toString (builtins.attrNames shells)'); do
  # A second evaluation from the cache fails: it wants "dynamic-derivations".
  hook=$(nix eval --no-eval-cache --raw "$gates/..#devShells.$system.$shell.shellHook")
  expect pass "dev-shell-leaves-PLTADDONDIR-$shell" dev_shell_leaves_addon_dir "$shell"
  expect pass "dev-shell-tries-polars-again-$shell" dev_shell_tries_polars_again "$shell"
done

expect pass release-scripts raco test "$gates/release/release-test.rkt"

[ "$failures" -eq 0 ] || { echo "$failures gate test(s) failed."; exit 1; }
echo "Gate scripts: all cases behave."
