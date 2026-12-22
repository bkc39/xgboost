# xgboost

Racket bindings for [XGBoost](https://xgboost.readthedocs.io/).

- **XGBoost documentation:** https://xgboost.readthedocs.io/
- **This package's API reference:** https://docs.racket-lang.org/xgboost/

The default API is high level:

```racket
#lang racket

(require xgboost)

(define dtrain
  (make-dmatrix '((1.0 2.0 0.5)
                  (2.0 1.0 1.5)
                  (3.0 0.5 0.0)
                  (0.5 3.0 2.0))
                #:labels '(3.5 3.5 6.5 2.0)))

(define booster
  (train dtrain
         #:objective "reg:squarederror"
         #:max-depth 2
         #:eta 0.2
         #:verbosity 0
         #:rounds 10))

(predict booster dtrain)
```

Use `(require xgboost/foreign)` for the contracted low-level DMatrix/Booster wrappers, and `(require xgboost/foreign/raw)` for direct C FFI bindings.

## Installation

```bash
raco pkg install xgboost
```

This also installs the native package for your platform, `xgboost-x86_64-linux`,
`xgboost-aarch64-linux` or `xgboost-aarch64-macosx` (macOS 12 or later). It
holds the XGBoost project's own CPU build, so you need no XGBoost, compiler or
CUDA toolkit. On Linux it needs glibc 2.17 or later. It uses the
system's `libstdc++`, or its own copy where Racket finds none, as a Racket from
Nix does not.

On x86_64 Linux with an NVIDIA GPU, whose driver supports CUDA 12.0 or later,
the install also downloads the XGBoost project's CUDA build (95 MB, and 183 MB on
disk) from PyPI; `#:params '((device . "cuda"))` then trains on the GPU. If it fails,
it says why, and the CPU build works. For a GPU added later:

```bash
racket -l- xgboost/fetch-cuda
```

Every program then loads the CUDA build, one that trains on the CPU too: at its
first DMatrix it starts the GPU, which takes about 0.3 s and 260 MiB of GPU memory,
and hangs if the driver does. Set `XGBOOST_DEVICE=cpu` to load the CPU build
instead; during the install, it also downloads nothing. `XGBOOST_DEVICE=cuda`
during the install downloads without looking for a GPU.

To use another build, set `XGBOOST_NATIVE_LIB_PATH` to a directory whose `lib/`
holds `libxgbcompat`.

## Development

Development uses [Nix](https://nixos.org/), which provides a reproducible
toolchain (Racket, CMake, the XGBoost C++ library, and the linters).

```bash
nix develop
```

Inside the dev shell, build and test the C++ library:

```bash
cmake -S cpp -B cpp/build -G Ninja -DBUILD_TESTING=ON
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
```

Run the Racket tests:

```bash
raco test xgboost/
raco test xgboost/examples/test/                       # the example harnesses
racket xgboost/examples/test/01-train-regression.rkt   # run one example's output
```

`nix build` runs both the package tests and the example harnesses under
`xgboost/examples/test/`. Each `xgboost/examples/NN-name.rkt` is a literate
`scribble/lp2` program woven into the docs; its runner and checks live in the
matching `xgboost/examples/test/NN-name.rkt`.

Every new public API or user-visible feature should land with an
example-backed E2E test unless that is impractical for runtime, platform, or
dependency reasons.

### Installing a checkout without Nix

```bash
scripts/install-checkout.sh
```

builds the native package for this machine and installs it and the checkout.
It needs Racket, `curl` and `unzip`, and Docker on Linux or the Xcode command
line tools and `zstd` on macOS.

### Linters

The dev shell provisions [Resyntax](https://docs.racket-lang.org/resyntax/)
(refactoring suggestions) and a pinned
[racket-review](https://github.com/Bogdanp/racket-review) as `raco-review`
(surface-level style/correctness checks). The gates in `.racket-dev.rktd` run
them:

```bash
scripts/resyntax-gate.sh origin/master   # suggestions on changed files
resyntax fix --local-git-repository . origin/master   # apply them
scripts/review-gate.sh                   # raco review over the package
```

The `Nix checks` CI workflow runs Resyntax over the whole package as a gate.

## Layout

- `cpp/` - C++ wrapper library (`libxgbcompat`) built with CMake, links against `pkgs.xgboost`.
- `xgboost/examples/` - runnable examples bundled with the package; selected fast RackUnit-backed examples run by default checks. See [`xgboost/examples/README.md`](xgboost/examples/README.md) for an indexed tour mapped to the upstream demos and tutorials.
- `xgboost/main.rkt` - high-level root API for `(require xgboost)`.
- `xgboost/foreign.rkt` - contracted low-level Racket wrappers.
- `xgboost/foreign/raw.rkt` - direct C FFI bindings.
- `xgboost/private/` - native library lookup, checks and installer.
- `native/` - the per-platform native packages; `scripts/release/` builds them.
- `flake.nix` - `cpp` and `racket` derivations.

See `AGENTS.md` for architecture notes and the full set of build/test commands.

## License, acknowledgements and AI disclosure

**License.** This package is distributed under **Apache-2.0**.

**Acknowledgements.** The gradient-boosting library and its algorithms are the
work of the [XGBoost contributors](https://github.com/dmlc/xgboost) at DMLC,
whose tutorials the manual follows.

**AI Disclosure.** This package and its documentation were created with the
use of AI tools.
