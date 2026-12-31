# xgboost

Racket bindings for [XGBoost](https://xgboost.readthedocs.io/) 3.5.0, the
gradient-boosting library.

```racket
#lang racket/base

(require datasets/core
         xgboost)

(define iris (load-dataset-table 'iris))

(define fit
  (xgb-classifier-fit iris "species" #:n-estimators 20 #:max-depth 3))

(xgb-classifier-predict fit '((5.1 3.5 1.4 0.2) (6.7 3.0 5.2 2.3)))
```

The [manual](https://docs.racket-lang.org/xgboost/) has

- [Getting Started](https://docs.racket-lang.org/xgboost/getting-started.html),
  the first chapter of the user guide,
- the [Modeling Cookbook](https://docs.racket-lang.org/xgboost/examples.html), a
  complete program for each kind of task,
- the [reference](https://docs.racket-lang.org/xgboost/reference.html).

Version 0.5 adds

- several labels for each row,
- objectives for expectiles, for a mean with its variance, and for errors by their share,
- `quantile-dmatrix`, and fits that need much less memory,
- the trees of a model as a table, and plots of trees, importances and scores,
- builds for CUDA 12 and CUDA 13.

Before an update, read [Changes since
0.4](https://docs.racket-lang.org/xgboost/changes-since-0_4.html), or [since
0.3](https://docs.racket-lang.org/xgboost/changes-since-0_3.html).

## Installation

```bash
raco pkg install xgboost
```

This also installs the XGBoost library, for Linux on x86_64 and aarch64 with
glibc 2.28 or later, and for macOS 12 or later on Apple silicon. On x86_64 Linux
with an NVIDIA GPU it also downloads the build for CUDA 12 or CUDA 13 that fits: see
[Training on a GPU](https://docs.racket-lang.org/xgboost/config.html).

## Development

```bash
nix develop                   # a shell with Racket, CMake, XGBoost and the linters
nix flake check               # what CI runs
scripts/install-checkout.sh   # install a checkout without Nix
```

The last one needs Racket, `curl` and `unzip`, and Docker on Linux or the Xcode
command line tools and `zstd` on macOS. [AGENTS.md](AGENTS.md) has the gates, the
architecture and the rules for a change.

## License, acknowledgements and AI disclosure

**License.** This package is distributed under **Apache-2.0**.

**Acknowledgements.** The gradient-boosting library and its algorithms are the
work of the [XGBoost contributors](https://github.com/dmlc/xgboost) at DMLC,
whose tutorials the manual follows.

**AI Disclosure.** This package and its documentation were created with the
use of AI tools.
