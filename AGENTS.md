# AGENTS.md

## Project Overview

This repository provides Racket bindings for XGBoost. The Racket package is now the `xgboost` collection:

- `(require xgboost)` is the high-level API for ordinary Racket data. **Use this by default.** DMatrix and Booster are wrapper structs whose underlying handles are reclaimed by Racket's GC; user code never calls `*-free!`.
- `(require xgboost/foreign)` is the contracted low-level wrapper layer. Returns `dmatrix` / `booster` wrapper structs over cpointers tagged `_DMatrix` / `_Booster`. The raw layer wires `(allocator … (deallocator))` so handles are still GC-reclaimed; the safe surface no longer exports explicit-free helpers.
- `(require (submod xgboost/foreign unsafe))` exposes `dmatrix-free!` and `booster-free!` for callers that need deterministic release (long-lived processes, very large in-flight matrices, migration from legacy explicit-free code). Both are idempotent: a second call hits the cpointer tag guard and raises `exn:fail:contract` instead of double-freeing.
- `(require xgboost/foreign/raw)` is the direct C FFI layer.
- Every native call in the safe layer returns through `xgb-check` / `xgb-probe` / `xgb-handle` (`foreign/error.rkt`), which checks the status and delivers the log lines that the calling OS thread has queued; the GC finalizer path (the `*-free/raw` deallocators) is the only call outside them.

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
  - `gate-scripts`: `scripts/test-gates.sh`, regression cases for the two gate scripts above and for `scripts/release/`.
  - `test`: `raco test xgboost/`, with four OpenMP threads that do not spin, as in the Nix checks.
  - `docs`: `scripts/docs-gate.sh`, `raco setup` as the catalog runs it; fails on any Scribble warning and on a package missing from `deps` and `build-deps`. Then it runs the programs of `README.md`.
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
raco test xgboost/examples/test/   # the programs of the cookbook alone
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
otherwise be misreported as "provided but not defined".

The `Nix checks` workflow runs `resyntax analyze` as a CI gate (the
`resyntax` job): a pull request fails if Resyntax reports any suggestion, so
run `resyntax fix` before pushing.

`scripts/install-checkout.sh` installs the checkout without Nix, with a native
package built from it (see "Native packages").

The default `nix build` runs `raco test ./xgboost/`, which tests the programs of the
cookbook too, except the one for the GPU.

To force re-provisioning of the dev-shell Racket user scope, remove `.racket-user/`.

## End-to-End Testing

### Nix path (CI-equivalent)

```bash
nix build          # builds cpp, installs pkg, runs raco test + examples
```

### raco catalog simulation (pre-submission check)

With a Racket that is not Nix's, and docker on Linux:

```bash
scripts/test-local.sh       # install the checkout, raco test, the examples
scripts/pkg-build-test.sh   # the same with pkg-build's `raco test --drdr`
raco pkg install --auto --skip-installed threading-lib  # the release scripts use it
racket scripts/release/build.rkt dist && scripts/release/test-install.sh dist
                            # install from a file:// catalog, as users do
```

### Results of Python XGBoost

`xgboost/tests/python/*.rktd` holds inputs, weights (`binary`), parameters, predictions,
scores by round, lines as Python prints them, the best iteration with its attributes,
`xgb.cv` output with its folds, also on sampled rows or with custom metrics, and
continued training, also on sampled rows, custom metrics, custom objectives and
scheduled learning rates, as Python XGBoost gives them.
`python-test.rkt` compares every file there. `python/predictions/` holds a small model's
training data, and the shape and values of each of its outputs, of ranges of its rounds
and from a base margin, for `prediction-shape-test.rkt`. `python/categorical/` holds
tables with text and integer categories, as columns, and what Python predicts for them
from pandas categoricals, for `categorical-test.rkt`, with its `xgb.cv` output, for
`categorical-cv-test.rkt`. `python/estimators/` holds what `XGBRegressor`,
`XGBClassifier`, `XGBRanker`, `XGBRFRegressor` and `XGBRFClassifier` are given, what they
give to `train`, and their predictions, scores and importances. `estimator-fixtures.rkt`
compares them, for `estimator-python-test.rkt`, `ranker-test.rkt` and `forest-test.rkt`.
No column is sampled there, as each platform draws the columns in its own way: a forest
with the default `colsample_bynode` has no fixture. `python/trees/` holds the text of
models and the rows of Python's `trees_to_dataframe` for each, with `#f` for a null, for
`trees-dataframe-test.rkt`; nothing is trained again, so the cells must be equal.
`python/other/` holds results of another shape:
`stopping.rktd` has scripted scores, and where Python's early stopping ends them, for
`training-test.rkt`, `ranking.rktd` has `xgb.cv` output for folds of whole queries,
`estimator-defaults.rktd` has what the estimators give to `train` without arguments,
`multi-label.rktd` has a model with several labels for each row, and `importance.rktd` has a
model and the bars of Python's `plot_importance`, for `plot-importance-test.rkt`.
`python/quantile/` holds what `QuantileDMatrix` gives: its bins, and what a model trained on
them predicts, for `python-test.rkt`.
No test or CI job needs Python. The files ship in the package, as every test does. To
write them again, from the repository root on x86_64-linux:

```bash
nix run .#python-fixtures    # writes the same bytes; a changed file is a changed result
```

It runs `scripts/fixtures/generate.py` with upstream's wheel from
`scripts/release/pins.rktd`, and stops if its version is not the pinned one. It
refuses data on which rounding could change a split.

`python-difference` (`python-fixture.rkt`) allows 1e-6, relative above 1. nixpkgs'
build gives the wheel's numbers exactly. Another platform may round otherwise: in
1000 trials that moved every weight up or down by one float32 step (2^-23), a
regression prediction changed by up to 6.0e-7, a probability by 1.2e-7 and a score
by 7.4e-8. A larger difference is not rounding: find it, do not widen the tolerance.

### The CUDA program (requires a physical NVIDIA GPU)

```bash
nix develop .#cuda
raco test xgboost/examples/test/24-cuda-regression.rkt xgboost/tests/gpu-estimators-test.rkt
```

## Architecture

### C++

- `cpp/include/xgbcompat/xgbcompat.hpp` - namespace plus `extern "C"` FFI surface.
- `cpp/src/examples.cpp` - hardcoded regression and binary classification demos.
- `cpp/src/xgbcompat.cpp` - C translation layer; catches C++ exceptions and returns integer status codes.
- `cpp/src/xgbcompat/detail/model_check.cpp` - walks a model before XGBoost reads it, and
  refuses what is cut off, nested too deep or of old multi-output trees. Its own readers
  (`model_reader.hpp`) must take every model that XGBoost takes, and leave to it what they
  cannot judge.
- `cpp/src/xgbcompat/detail/tree_check.cpp` - refuses a model whose node numbers and other
  indices are outside what they index, or whose trees are not trees. XGBoost checks few of them.
  A rule must hold for every sound model, of older versions too: a pruned tree keeps its deleted
  nodes, and a model that XGBoost 3.0 trained on with more features has trees with fewer. A model
  continued with another number of classes, targets or quantiles has iterations of several sizes,
  but `num_parallel_tree` cannot change while there are trees. `num_feature` may be up to
  2^32-1, as in XGBoost, though a tree can only split on features below 2^31.
- `cpp/src/xgbcompat/detail/update_check.cpp` - refuses `process_type=update` for a sound model
  that XGBoost would leave its memory on, and gives the booster its trees back. It looks only
  when `process_type` is given: a later change of `num_class`, `num_target` or
  `num_parallel_tree` during an update is not seen here.
- `cpp/src/xgbcompat/booster/splits.cpp` - finds the first split of a model that is inside a
  bin of a quantile DMatrix: one whose value is not among the cuts of the feature. The cuts of
  a feature of numbers start with -infinity, those of categories do not. A split of a pruned,
  deleted node does not count.
- `cpp/src/xgbcompat/dmatrix/quantile.cpp` - makes a quantile DMatrix from rows, columns, CSR or
  CSC. XGBoost asks for its data several times, through the callbacks of
  `detail/batch_source.cpp`: no exception may leave them, so one is kept until XGBoost returns.
- `cpp/tests/xgbcompat/booster/damaged_models_test.cpp` - damages 300 models at random and uses
  each in a process of its own. After a change to the check, or a new XGBoost, run more:
  `XGBCOMPAT_DAMAGED_MODELS=3000 cpp/build/xgbcompat_tests --gtest_filter='*Damaged*'`.
- `cpp/tests/xgbcompat_test.cpp` - GoogleTest coverage for native behavior.

### Racket

The Racket side is split into small, logically coherent modules. Every
top-level module path is a thin *re-export facade*; the implementation lives
in sub-collection modules (target ≤ 500 lines/file).

- `xgboost/info.rkt` - package metadata and native-library pre-install hook.
- `xgboost/main.rkt` - facade for the high-level API; re-exports `core/*`.
- `xgboost/core/*.rkt` - high-level implementation: `input`,
  `row-values`, `input-contracts`, `query-contracts`, `query-limits`, `training-contracts`,
  `kept-rankings`, `categories`, `category-contracts`, `prediction-contracts`, `features`, `global`,
  `constructor`, `dmatrix`, `quantile`, `quantile-contracts`,
  `booster`, `evaluation`, `callback`, `train`, `folds`, `cv`, `predict`, `persist`,
  `parameter-table`, `hyperparameters`, `classes`, `estimator-attribute`,
  `estimator-contracts`, `fit-matrix`, `estimator`, `ranker`, `model-contracts`, `tree-nodes`,
  `trees`. `cv` trains with the loop of `train.rkt`.
  Every input to `dmatrix`, `train`, `cv`, `predict` and the setters goes through
  `core/input.rkt`, the labels, weights and margins of its rows through `core/row-values.rkt`; `core/categories.rkt` codes the categorical columns, and keeps the categories in the
  DMatrix struct and in the model's attribute `xgboost-rkt:categories`. The input never
  makes array-interface JSON; `foreign/array-interface.rkt` does, from a pinned copy,
  for the `xgb_*` functions that take JSON. Its `f32-column-table` holds the addresses of
  columns in memory that the collector updates, so columns are not copied, except a vector
  that is not a whole block of the collector's.
  XGBoost scores the rows of a quantile DMatrix wrongly, without an error, if a split of the
  model is inside a bin: what predicts or evaluates must call `check-known-bins` of
  `core/query-limits.rkt`, and what trains `check-quantile-use`, and `check-evaluation-bins`
  for each evaluation set before the first round. `foreign/booster/bins.rkt`
  keeps, for each booster, the matrices that are known to be right, by their token `cuts`,
  which is `eq?` for matrices with the same bins; only for another one does the shim compare
  the splits with the bins. All that changes the trees, or the kind of booster, must call
  `forget-bins!`.
  XGBoost ends the process, or goes by old data, for some data that its objectives and
  metrics take. So what trains calls `check-queries` right before each round, as the last check,
  and what evaluates calls `check-scored-labels` for each set. The native round or scoring
  then goes through `train-checked!` or `score-checked`.
  `core/kept-rankings.rkt` compares what a DMatrix is with what it was when XGBoost ranked it.
  It notes that right after the native call, in uninterruptible mode: what runs there must not
  call XGBoost, deliver log lines or run a callback. Of a call that failed it keeps both notes,
  the old and the new, unless XGBoost surely refused to rank the data.
  A parallel thread (`#:pool`) that enters atomic mode in uninterruptible mode never ends. So a
  native call that allocates there needs `#:merely-uninterruptible? #t` for its `allocator`.
  Outside it, atomic mode moves the call of a parallel thread to the main OS thread, and
  XGBoost keeps its last error, log callback and global configuration for each OS thread: so
  every `allocator` of `foreign/raw` has that keyword.
  An update of trees (`process_type=update`) that has begun, or a round of one that failed, is
  not in the configuration or the snapshot of a booster, and a wrong round then ends the
  process. `foreign/booster/tree-updates.rkt` follows it, so each round must go through
  `train!`, after `prepare-round!`. A native call that changes the trees without a new count of
  rounds, or that starts an update, must call `forget-predictions!`: XGBoost tells the
  predictions that it keeps by that count alone. What our records say of a change of the
  parameters is stored only once the native call has returned 0.
  XGBoost leaves the learning rate of a forest divided after a round that failed;
  `foreign/booster/learning-rate.rkt` puts it right.
  `check-queries` skips a round whose data and parameters are those that it last checked, so
  what replaces a model or changes a parameter must go through `replace-model!` or
  `change-params!`.
- `xgboost/estimators.rkt` - the contracts of the `xgb-*-fit` functions, which `main.rkt`
  re-exports. A table in `core/hyperparameters.rkt` states each hyperparameter once: its
  default, contract and names in XGBoost; the tables of the ranker and the forests change
  some rows of the regressor's or the classifier's. The keywords, the contracts and the
  check of `#:params` come from it. `core/estimator.rkt` trains with `core/train.rkt`, whose
  internal `#:who` puts the caller's name in the errors, and whose internal `#:own-bins?` skips
  the comparison of the bins with the parameters. So `core/fit-matrix.rkt` alone decides
  whether a fit trains on a quantile DMatrix: only where the model and the scores are equal to
  those of the values, bit for bit, and where enough cells have a value. The estimators predict
  in place where Python's do, as `dart` rounds otherwise.
  The attribute `xgboost-rkt:estimator` keeps the classes and the missing marker.
- `xgboost/plot.rkt` - facade, with the contracts, of the plots in `xgboost/plot/*.rkt`:
  `importance`, `tree` with `layout` (the places of its nodes), `history`, `image` (files) and
  `text` (the numbers and names in a plot). They use
  `plot/no-gui` and `pict`, never `plot` or `racket/gui`, so they need no display. `main.rkt`
  must not require them: `tests/plot-load-test.rkt` checks that `xgboost` does not load the
  plot library. `tests/drawn.rkt` reads the texts, bars, boxes and lines of a picture.
- `xgboost/foreign.rkt` - facade for the safe contracted layer; re-exports
  `foreign/*` and defines the `unsafe` submodule.
- `xgboost/foreign/*.rkt` - safe-layer implementation: `error`, `log`,
  `pointer`, `structs`, `global`, `array-interface`, `dmatrix/{create,metadata,ops}`,
  `booster/{core,bins,coefficients,kept-predictions,kept-outputs,tree-updates,learning-rate,global-config,ruinous-params,output-widths,derived,predict,persist,inspect,slice-contract}`.
- `xgboost/foreign/raw.rkt` - facade for the direct C FFI layer; re-exports
  `foreign/raw/{library,global,dmatrix,booster,os-thread}.rkt` (`define-ffi-definer`
  bindings). A buffer of one block goes to the shim as the vector itself, never
  as its address, and no such binding may be `#:blocking?` or `#:async-apply`:
  Racket CS resolves the address after the last point where it can collect, and
  no collection runs during the call. Racket 9.0 to 9.3: `ffi-call/callable` in
  `racket/src/cs/rumble/foreign.ss` adds `__collect_safe` for those two options
  only, and `make-ftype-scheme-object-pointer` is described in
  `racket/src/ChezScheme/csug/foreign.stex`.
  `tests/foreign-collection-test.rkt` moves the vectors and checks that the table
  of columns has the columns themselves; `tests/peak-memory-test.rkt` measures that
  the native code does not copy them.
- `xgboost/tests/*.rkt` - cross-cutting integration tests; module-local unit
  tests live in `module+ test` submodules.
- `xgboost/private/native-location.rkt` - finds the native library, in the order
  `$XGBOOST_NATIVE_LIB_PATH/lib`, `xgboost/native-libs/`, the platform package
  (with the downloaded CUDA library in front of it, if there is one);
  words every message about a missing, broken or mismatched one. In an
  executable of `raco exe`, the package is the one it was built with, and a
  downloaded CUDA library is ignored.
- `xgboost/private/native-library.rkt` - loads it and checks `xgb_abi_version`.
- `xgboost/private/install-xgboost-native.rkt` - the pre-installer: copies the
  libraries of `$XGBOOST_NATIVE_LIB_PATH/lib` into `native-libs/`, refuses a
  platform package older than `native-version`, and warns when a library staged
  in `native-libs/` shadows the package or has another ABI version; then
  `setup-cuda!`.
- `xgboost/private/cuda-*.rkt`, `cuda-*-wheel.rktd`, `xgboost/fetch-cuda.rkt` - the
  CUDA library; see "The CUDA library" below.
- `xgboost/examples/NN-name.rkt` - literate `scribble/lp2` programs, the pages of the
  Modeling Cookbook. Each is a plain program: it trains when it runs, prints the few
  results that the page is about, each with a label, and provides the names that
  `xgboost/examples/test/NN-name.rkt` checks. That test holds the results which the page
  states of its model, with a margin for other platforms; what the page says of the library
  in general is tested in `xgboost/tests/`.
  It requires `xgboost`, as the program does, and not `../../main.rkt`: the Nix checks test
  the checkout with an installed copy, whose structs are other ones.
  `xgboost/info.rkt` keeps `raco test` from the programs themselves, and
  `xgboost/examples/test/info.rkt` has the time limits and omits the CUDA program.
- `xgboost/scribblings/guide/` - the chapters of the user guide. Their examples run
  when the manual is built, in the evaluator of `scribblings/utils.rkt`: it starts
  empty, so a chapter shows every `require`, and in a new directory. A native library
  is therefore needed to build the manual. `tests/guide-test.rkt` checks what a chapter
  says of its results, `tests/changes-test.rkt` the names, calls and errors of its
  "Changes since" chapters, and `tests/docs-tags-test.rkt` that no tag is lost.
- `xgboost/scribblings/reference/` - the pages of the reference, one for each topic, which
  `scribblings/reference.scrbl` puts in order. `common.rkt` there has the bindings that all of
  them link to, and the evaluator of their examples. A page has its own evaluator, so its
  examples define what they use.

Every new public API or user-visible feature should include an
example-backed E2E test in the same change set unless that is impractical.

## The CUDA library (x86_64-linux only)

Users get one of upstream's own CUDA builds, the PyPI wheels that
`xgboost/private/cuda-{12,13}-wheel.rktd` pin by url, sha256 and size, member by member.
Each pin also has the first NVIDIA driver for its CUDA, and `oldest-gpu`, ten times the
lowest compute capability the library has code for (`cuobjdump --list-elf`): look again
with a new wheel. The CUDA 12 wheel runs wherever the CUDA 13 one does.

- `cuda-choice.rkt` is the rule: which wheel fits a driver and its GPUs, and why none does.
- `cuda-setup.rkt`, from the pre-installer, honours `XGBOOST_DEVICE`, never acts
  for pkg-build or in a Nix build, and asks the driver for its version and GPUs by running
  `cuda-driver.rkt` in a subprocess with a time limit, at every setup. It keeps a library
  that is there and works, and otherwise fetches the newest CUDA that fits. Every failure is
  one line on stderr, and never fails the install. The probe tells the driver's version beside
  an error of `cuInit` too. Where it did not learn it, only `fetch-cuda` asks the driver in
  its own process, as programs do, so that it does not keep a library they refuse.
- `cuda-fetch.rkt` downloads, verifies, unpacks into `<version>-cuda<N>.part` and renames,
  under a file lock, to `xgboost-cuda/<version>-cuda<N>` in the addon directory, or in the
  share directory for an installation-wide package. Up to 0.4 it was `<version>`. Setup never
  deletes a directory of another version; it tells of it once, and leaves `<name>.told`.
- At run time `cuda-library.rkt` chooses among the installed ones by the driver's version
  alone: `cuDriverGetVersion` works without `cuInit`, in 5 ms, and opens no device. Of two it
  takes CUDA 12, since setup adds that one for a GPU that CUDA 13 has no code for. It loads that `libxgboost.so` before the platform package's
  `libxgbcompat`, whose own copy then gives way: the loader matches by soname. An
  `XGBOOST_NATIVE_LIB_PATH` or staged library is used as it is, without CUDA, and so
  is a package whose `xgboost-version` is not the wheels'. If `libxgbcompat` then
  fails to load, that is an error: the CUDA `libxgboost` stays mapped, and would
  serve the CPU one's `libxgbcompat` too.
- Where the loader does not find `libcuda.so.1`, as in a Racket from Nix,
  `cuda-driver.rkt` loads it by path, and XGBoost then finds it too.
- `loader.rkt` calls `dlopen` itself. Use it for every library looked up by name:
  `ffi-lib` falls back to a file of the current directory, which may be anyone's.

The tests use a local server, injected probe results, and stub libraries that `cc`
builds from `xgboost/tests/stub.c`; the real download is in
`scripts/release/test-install.sh`.

The flake's `cpp-cuda` and `.#cuda` shell build the shim against the pinned CUDA 12
library, to try a change in `cpp/` on a GPU before a release:

```bash
nix develop .#cuda

raco test xgboost/examples/test/24-cuda-regression.rkt xgboost/tests/gpu-estimators-test.rkt
```

The tests skip where `cuda-available?` is `#f`, that is, on a CPU build. They are not in
the default test suite.

## Native packages

`native/xgboost-{x86_64-linux,aarch64-linux,aarch64-macosx}` are the sources of
the packages `xgboost/info.rkt` depends on by `#:platform`. A checkout's have no
binaries: the dev shell and the Nix builds link or copy them to satisfy the
dependency, and load `$XGBOOST_NATIVE_LIB_PATH`. `scripts/release/build.rkt`
makes the real ones:

- XGBoost is not compiled. `scripts/release/pins.rktd` pins upstream's PyPI
  wheels (CPU, manylinux_2_28 and macOS 12), the sdist whose headers the shim is
  built against, and conda-forge's `libstdc++` for Linux, each by url, sha256 and
  size. Their files are packaged byte for byte, in the layout their rpaths expect;
  only `libstdc++` is stripped. `libxgboost` gets the name of its soname, which has
  XGBoost's major version: `libxgboost.so.3`, `libxgboost.3.dylib`. The macOS one
  does without OpenMP: it uses a thread pool of upstream's own.
- Linux needs glibc 2.28, the floor of upstream's wheels and just what the images of
  the package server have.
- `native-libs/fallback/libstdc++.so.6` is loaded only where the loader finds no
  other, as in a Racket from Nix. Keep it at least as new as any the wheels need:
  once loaded it serves every library in the process. `test-install.sh` loads it in
  a container without a libstdc++.
- `build.rkt` adds `xgboost-version` to the package's `info.rkt`, from the pins.
- `libxgbcompat` is built by `build-shim.sh`, in the pinned manylinux image on Linux.
- `gates.rkt` checks each binary's glibc, libstdc++ and macOS floor, needed
  libraries, rpaths and size, and the shim for build paths; loading
  `xgboost/foreign/raw` then checks the ABI version and every export.
- `manifest.rktd` records the source commit, the pins and every file's sha256,
  for the record: nothing reads it, as `raco pkg` checks the zip's checksum.

To move to another XGBoost, change every pin together, `cuda-{12,13}-wheel.rktd` too, and
`nix/xgboost.nix`, which the dev shell has; then run `nix run .#python-fixtures`.

### The ABI version

A release whose exported functions differ from those of the last release has the next ABI
version. The number takes one step per release, not one per change: while the current one is
not released, a further change keeps it. The first change after a release does in one commit:

1. bump `XGB_ABI_VERSION` (`cpp/`) and `abi-version` (`native-library.rkt`);
2. bump `native-version` (`xgboost/info.rkt`) and the three `native/*/info.rkt`;
3. add `(<abi> "<native-version>")` to the end of `native-abi-versions`
   (`xgboost/info.rkt`), which lists the first native version of each ABI.

`release-test.rkt` and the build fail when these disagree. A native package may
be newer than `native-version`, never older; the ABI version, checked at load,
decides whether a newer one fits.

### Releasing

0. For the first native release only: on pkgs.racket-lang.org, point `xgboost` at
   `https://github.com/bkc39/xgboost.git?path=xgboost#v0.1` before merging. It
   serves `#master`, which would need native packages the catalog does not have.
1. Set the same new version in `native-version` (`xgboost/info.rkt`) and in the
   three `native/*/info.rkt`; merge.
2. Tag that commit `v<native-version>` and push the tag. `release.yml` builds,
   gates and installs the three packages and drafts a GitHub Release. Running it
   again replaces the draft's files; it refuses to touch a published release.
3. The owner publishes the draft.
4. On pkgs.racket-lang.org, point each `xgboost-<platform>` (the first time,
   create the three) at
   `https://github.com/bkc39/xgboost/releases/download/v<native-version>/xgboost-<platform>.zip`,
   and only then `xgboost` at the tag
   (`https://github.com/bkc39/xgboost.git?path=xgboost#v<native-version>`).

With a new ABI version no order of step 4 is safe: the published `xgboost`
refuses the new native packages at load, and the new `xgboost` does not install
with the old ones. Make the four edits back to back, natives first; who installs
or updates in between runs `raco pkg update` once more.

A release of `xgboost` alone keeps `native-version`. Its tag drafts nothing:
`release.yml` installs it with the published native packages instead.

## Nix Notes

`flake.nix` provides:

- `packages.cpp` - CMake-built shared library plus gtests.
- `packages.racket` - Racket package build and tests, where polars has a native package.
- `packages.docs` - the manual, built offline; fails on Scribble warnings.
- `packages.review` / `packages.racket-review` - `raco review` over the
  package, with racket-review pinned in `nix/racket-review.nix`.
- `packages.no-emails` - fails on an email address in a tracked file.
- `packages.python-fixtures` - writes `xgboost/tests/python/` (x86_64-linux only).
- `packages.copy-native-libs` - helper for non-Nix workflows.
- `devShells.default` - toolchain and link-mode Racket package install.
- `packages.cpp-cuda` - CUDA-enabled shared library (x86_64-linux only).
- `devShells.cuda` - CUDA toolchain and link-mode install (x86_64-linux only).

The package install command should use `--name xgboost` so Racket registers the intended collection name instead of a store-derived name.

The sandboxed `racket` build cannot reach the package catalog, so it installs
`polars` from the `rkt-polars` flake input, its native package from the zip of
polars' release, and polars' Racket dependencies from that flake's fixed-output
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

It installs `datasets-core` from the `datasets` input, bkc39/datasets pinned to a
revision, whose version must satisfy `deps` in `xgboost/info.rkt`.

The pin is polars' v0.5, the oldest version that `deps` in `xgboost/info.rkt` takes;
the dev shell and the catalog simulation use the catalog's. To move it, set the
`rkt-polars` input to the commit of the tag, `polarsNativeVersion` to the
`native-version` of its `polars/info.rkt`, and the hashes of `polarsNative` to the
SHA-256 of the three zips of the release; then run `nix flake lock`.
