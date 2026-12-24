#lang scribble/manual

@(require (for-label racket/base
                     "../main.rkt"))

@title[#:tag "user-guide"]{User Guide}

This guide is a task-oriented tour of the high-level @racketmodname[xgboost] API.
It follows the same arc as the
@hyperlink["https://xgboost.readthedocs.io/en/stable/python/python_intro.html"]{Python
package introduction} — loading data, setting parameters, training, predicting,
and inspecting a model — adapted to Racket. For the precise contract of every
procedure, see the @secref["reference"].

@section{Installation}

Install from the Racket package catalog:

@commandline{raco pkg install xgboost}

This also installs the native package for your platform:
@tt{xgboost-x86_64-linux}, @tt{xgboost-aarch64-linux} or
@tt{xgboost-aarch64-macosx} (macOS 12 or later). It holds the XGBoost project's
own CPU build, so no XGBoost installation of your own is required. On Linux it
needs glibc 2.17 or later. It uses the system's @tt{libstdc++}, or its own copy
where there is none to find.

On x86_64 Linux with an NVIDIA GPU, the install also downloads a CUDA build of
XGBoost; see @secref["gpu-training"].

To use another build of the native library, set the environment variable
@envvar{XGBOOST_NATIVE_LIB_PATH} to a directory whose @filepath{lib} holds
@tt{libxgbcompat}. A program made with @exec{raco exe} and
@exec{raco distribute} carries the CPU build, never uses a downloaded CUDA build,
and obeys the variable too; it does not carry the library of @tt{polars}, whose
manual says how to supply it.

Everything in this guide uses the default high-level module:

@racketblock[(require xgboost)]

@include-section["guide/getting-started.scrbl"]
@include-section["guide/data.scrbl"]
@include-section["guide/parameters.scrbl"]
@include-section["guide/training.scrbl"]
@include-section["guide/prediction.scrbl"]
@include-section["guide/ranking.scrbl"]
@include-section["guide/objectives.scrbl"]
@include-section["guide/recipes.scrbl"]
@include-section["guide/inspection.scrbl"]
@include-section["guide/config.scrbl"]
