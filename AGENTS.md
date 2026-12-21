# AGENTS.md

## Project Overview

This repository provides Racket bindings for XGBoost. The Racket package is now the `xgboost` collection:

- `(require xgboost)` is the high-level API for ordinary Racket data. **Use this by default.** DMatrix and Booster are wrapper structs whose underlying handles are reclaimed by Racket's GC; user code never calls `*-free!`.
- `(require xgboost/foreign)` is the contracted low-level wrapper layer. Returns `dmatrix` / `booster` wrapper structs over cpointers tagged `_DMatrix` / `_Booster`. The raw layer wires `(allocator … (deallocator))` so handles are still GC-reclaimed; the safe surface no longer exports explicit-free helpers.
- `(require (submod xgboost/foreign unsafe))` exposes `dmatrix-free!` and `booster-free!` for callers that need deterministic release (long-lived processes, very large in-flight matrices, migration from legacy explicit-free code). Both are idempotent: a second call hits the cpointer tag guard and raises `exn:fail:contract` instead of double-freeing.
- `(require xgboost/foreign/raw)` is the direct C FFI layer.

The native bridge is a C++ shared library, `libxgbcompat`, built with CMake and linked against `pkgs.xgboost`.

## Owner rules

- Style: the racket-dev plugin's `style-rules` skill
  (`racket-dev:style-rules`) is the owner's review checklist; load it before
  writing or reviewing Racket here.
- Every review finding gets a minimal regression test that fails without its
  fix.
- The package supports every Racket 9.x release: `info.rkt` requires `base`
  9.0, and the catalog-simulation workflow installs and tests on 9.0, 9.1,
  9.2 and stable. A dependency that needs a newer Racket goes only in a
  package that may require it (never in `xgboost`'s own `deps` or
  `build-deps`).
- A test that could hang is bounded (a timeout, `sync/timeout`, or a
  `test-timeouts` entry in `info.rkt`), never left to the runner's default.
- A change is done when the gates in `.racket-dev.rktd` are green:
  - `compile`: `raco make` of the package, tests and examples.
  - `resyntax`: `scripts/resyntax-gate.sh`, files changed since the merge-base with `origin/master`.
  - `review`: `scripts/review-gate.sh`, the pinned `raco-review`.
  - `gate-scripts`: `scripts/test-gates.sh`, regression cases for the two gate scripts above.
  - `test`: `raco test xgboost/`.
  - `docs`: `scripts/docs-gate.sh`, `raco setup` as the catalog runs it; fails on any Scribble warning.
  - `check`: `nix flake check` (manual, `raco review`, no email addresses).
- Run them with `racket <racket-dev-plugin>/plugins/racket-dev/hooks/gate.rkt . all`
  (or one by name); the pre-push hook runs every gate but `check`.

## Build Commands

```bash
nix build
nix build .#cpp
nix develop
./result/bin/xgboost
```

Inside `nix develop`:

```bash
cmake -S cpp -B cpp/build -G Ninja -DBUILD_TESTING=ON
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure

raco test xgboost/
# Each xgboost/examples/NN-name.rkt is a literate scribble/lp2 program; its
# runner + RackUnit checks live in xgboost/examples/test/NN-name.rkt (CUDA
# self-skips on CPU).
raco test xgboost/examples/test/
racket -l xgboost
```

The dev shell also provisions two Racket linters:
[Resyntax](https://docs.racket-lang.org/resyntax/) (the pinned fork, in the
user scope) and [racket-review](https://github.com/Bogdanp/racket-review)
(pinned in `nix/racket-review.nix`, on `PATH` as `raco-review`):

```bash
scripts/resyntax-gate.sh origin/master                # suggestions on changed files
resyntax fix --local-git-repository . origin/master   # apply them
scripts/review-gate.sh                                # raco review over xgboost/
```

Note: `raco review` does not expand macros, so the pure re-export facades
(`main.rkt`, `foreign.rkt`, `foreign/raw.rkt`) and `info.rkt` carry a
`#|review: ignore|#` directive — every `contract-out` re-export would
otherwise be misreported as "provided but not defined". In the literate
examples it reads each chunk apart, so `scripts/review-gate.sh` drops the
`run-example` "never used" finding there and nothing else.

The `Nix checks` workflow runs `resyntax analyze` as a CI gate (the
`resyntax` job): a pull request fails if Resyntax reports any suggestion, so
run `resyntax fix` before pushing.

`scripts/build-so.sh` builds the native library and stages it under
`xgboost/native-libs/candidates/<platform>/`. After running it, a plain
`raco pkg install` works without Nix:

```bash
./scripts/build-so.sh linux          # → candidates/linux-cpu/
./scripts/build-so.sh linux-cuda     # → candidates/linux-cuda/  (x86_64 only)
./scripts/build-so.sh darwin         # → candidates/darwin/

# Then install the Racket package (pre-installer picks the right candidate):
raco pkg install --name xgboost ./xgboost
```

On Linux the pre-installer prefers a CUDA candidate if present, then falls back
to the CPU one.

The default `nix build` runs both `raco test ./xgboost/` and the example
harnesses under `xgboost/examples/test/` (every `xgboost/examples/NN-name.rkt`
is a literate `scribble/lp2` program; its runner and RackUnit checks live in the
matching `xgboost/examples/test/NN-name.rkt`). The CUDA harnesses self-skip on
CPU-only builds.

To force re-provisioning of the dev-shell Racket user scope, remove `.racket-user/`.

## End-to-End Testing

### Nix path (CI-equivalent)

```bash
nix build          # builds cpp, installs pkg, runs raco test + examples
```

### raco catalog simulation (pre-submission check)

This reproduces what the Racket package catalog does: fresh install from
candidates, no Nix environment, no XGBOOST_NATIVE_LIB_PATH.

```bash
# Start from a clean slate inside nix develop (provides racket)
nix develop --command bash -c "
  raco pkg remove xgboost 2>/dev/null || true
  rm -f xgboost/native-libs/libxgbcompat.* \
        xgboost/native-libs/libxgboost.*   \
        xgboost/native-libs/libgomp.so.1
  raco pkg install --name xgboost ./xgboost
  raco test xgboost/
  raco test xgboost/examples/test/
"
```

The pre-installer reads from `native-libs/candidates/<platform>/` and copies
the `.so` files into `native-libs/` — this is the path that `raco pkg install`
from the catalog would follow. Tests must pass with no Nix store paths on
`LD_LIBRARY_PATH`.

### CUDA examples (requires physical NVIDIA GPU)

```bash
nix develop .#cuda
racket xgboost/examples/test/24-cuda-regression.rkt
racket xgboost/examples/test/25-cuda-classification.rkt
```

## Architecture

### C++

- `cpp/include/xgbcompat/xgbcompat.hpp` - namespace plus `extern "C"` FFI surface.
- `cpp/src/examples.cpp` - hardcoded regression and binary classification demos.
- `cpp/src/xgbcompat.cpp` - C translation layer; catches C++ exceptions and returns integer status codes.
- `cpp/tests/xgbcompat_test.cpp` - GoogleTest coverage for native behavior.

### Racket

The Racket side is split into small, logically coherent modules. Every
top-level module path is a thin *re-export facade*; the implementation lives
in sub-collection modules (target ≤ 500 lines/file).

- `xgboost/info.rkt` - package metadata and native-library pre-install hook.
- `xgboost/main.rkt` - facade for the high-level API; re-exports `core/*`.
- `xgboost/core/*.rkt` - high-level implementation: `coerce`, `global`,
  `dmatrix`, `booster`, `train`, `predict`, `persist`.
- `xgboost/foreign.rkt` - facade for the safe contracted layer; re-exports
  `foreign/*` and defines the `unsafe` submodule.
- `xgboost/foreign/*.rkt` - safe-layer implementation: `error`, `structs`,
  `global`, `array-interface`, `dmatrix/{create,metadata,ops}`,
  `booster/{core,predict,persist,inspect}`.
- `xgboost/foreign/raw.rkt` - facade for the direct C FFI layer; re-exports
  `foreign/raw/{library,global,dmatrix,booster}.rkt` (`define-ffi-definer`
  bindings).
- `xgboost/tests/*.rkt` - cross-cutting integration tests; module-local unit
  tests live in `module+ test` submodules.
- `xgboost/private/install-xgboost-native.rkt` - copies `libxgbcompat.*` from `$XGBOOST_NATIVE_LIB_PATH/lib` into `native-libs/`.
- `xgboost/examples/NN-name.rkt` - literate `scribble/lp2` programs woven into
  the Examples chapter; each exports a `run-example` thunk and does no top-level
  work. The runner (`module+ main`) and RackUnit checks (`module+ test`) live in
  the companion `xgboost/examples/test/NN-name.rkt` (lp2 submodules can't see
  chunk-level bindings). `xgboost/examples/test/info.rkt` carries the per-test
  timeouts.

Every new public API or user-visible feature should include an
example-backed E2E test in the same change set unless that is impractical.

## CUDA Build (x86_64-linux only)

```bash
# Build CUDA-enabled .so and install to xgboost/native-libs/
./scripts/build-so.sh linux-cuda
# or equivalently:
nix build .#cpp-cuda
nix run .#copy-native-libs-cuda

# Enter the CUDA dev shell
nix develop .#cuda

# Run CUDA examples (requires a physical NVIDIA GPU)
racket xgboost/examples/test/24-cuda-regression.rkt
racket xgboost/examples/test/25-cuda-classification.rkt
```

CUDA examples check availability via `xgboost-build-info` (JSON key `USE_CUDA`) and skip
gracefully on CPU-only builds. They are NOT in the default `nix build` test suite.

## Nix Notes

`flake.nix` provides:

- `packages.cpp` - CMake-built shared library plus gtests.
- `packages.racket` - Racket package build and tests.
- `packages.docs` - the manual, built offline; fails on Scribble warnings.
- `packages.review` / `packages.racket-review` - `raco review` over the
  package, with racket-review pinned in `nix/racket-review.nix`.
- `packages.no-emails` - fails on an email address in a tracked file.
- `packages.copy-native-libs` - helper for non-Nix workflows.
- `devShells.default` - toolchain and link-mode Racket package install.
- `packages.cpp-cuda` - CUDA-enabled shared library (x86_64-linux only).
- `packages.copy-native-libs-cuda` - copies CUDA `.so` to `native-libs/` (x86_64-linux only).
- `devShells.cuda` - CUDA toolchain and link-mode install (x86_64-linux only).

The package install command should use `--name xgboost` so Racket registers the intended collection name instead of a store-derived name.

The sandboxed `racket` build cannot reach the package catalog, so it installs
`polars` from the `rkt-polars` flake input (pinned to the revision glmnet
uses) and polars' Racket dependencies from that flake's fixed-output
`racket-deps`. `racket-deps` installs gregor, tzdata and threading from the
live catalog, unpinned (bkc39/rkt-polars#146), so a catalog update to one of
them makes `nix flake check` fail with `hash mismatch in fixed-output
derivation` for `racket-deps`. To recover:

1. if rkt-polars' `flake.nix` already has the new `outputHash`, move the
   `rkt-polars` pin in `flake.nix` to that revision, run `nix flake lock`, and
   commit both files;
2. otherwise set it there to the `got:` hash from the error, then do 1;
3. to unblock xgboost before that lands, use
   `rkt-polars.packages.${system}.racket-deps.overrideAttrs (_: { outputHash =
   "<got>"; })` in the `racket` build, and drop the override at 1.

## Future Work

- **Native plotting.** The user guide's "Inspecting a Model" section is the
  analogue of XGBoost Python's *Plotting* docs, but it only exposes data
  (`booster-dump`, `booster-feature-score`) and suggests piping `dot` output to
  graphviz. A native rendering built on the Racket
  [`plot`](https://docs.racket-lang.org/plot/) library — feature-importance bar
  charts, and possibly tree diagrams — would be a good follow-up.
