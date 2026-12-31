#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-process"]{Version, CUDA and Settings}

@section{Version}

@defproc[(xgboost-version) string?]{
Returns the linked XGBoost version string.
}

@defproc[(xgboost-build-info) string?]{
Returns XGBoost build information as a JSON string. @racket["CUDA_VERSION"] tells the CUDA
builds apart, as @tt{[13, 3]}; the CPU build does not have it.
}

@defproc[(cuda-available?) boolean?]{
Returns @racket[#t] when the loaded XGBoost was compiled with CUDA support (the
@racket["USE_CUDA"] key of @racket[xgboost-build-info] is set). It does not say
whether the machine has a GPU: where there is none, a build with CUDA support
warns and trains on the CPU.
}

@section{The CUDA Build}

@commandline{racket -l- xgboost/fetch-cuda}

Downloads the CUDA build of XGBoost that fits this machine from PyPI, checks its SHA-256,
and installs it in @filepath{xgboost-cuda} under @racket[(find-system-path 'addon-dir)], for
every later @racket[(require xgboost)] of the same user. It downloads nothing if there is an
intact copy that works, there or in the directory of an installation-wide package. Where no
GPU answers, it keeps a copy that the driver, if any, can run, and otherwise takes the CUDA 12
build; @envvar{XGBOOST_DEVICE}, as @litchar{cuda12} or @litchar{cuda13}, names one. It exits with
status 1, and leaves the build in use as it is, if it fails or the platform is not x86_64
Linux. @secref["gpu-training"] says which build fits, and when @exec{raco pkg install xgboost}
does the same by itself. To free the space, delete the directory.

@section{Process Configuration}

@defproc[(xgboost-global-config) string?]{
Returns XGBoost's process-global configuration as a JSON string. A parallel thread, one with
@racket[#:pool], has its own.
}

@defproc[(xgboost-set-global-config! [config string?]) void?]{
Sets XGBoost's process-global configuration from a JSON string, or in a parallel thread its own.
}

@defproc[(xgboost-register-log-callback! [callback (or/c #f (-> string? any/c))])
         void?]{
Registers a process-global XGBoost log callback, replacing any earlier one.
Passing @racket[#f] unregisters it and restores XGBoost's default sink, which
writes to standard error.

The callback receives log messages as strings. XGBoost never calls it
directly: lines are queued while a native call runs and delivered, in order,
on the calling Racket thread after that call returns, before the
@racketmodname[xgboost] function that made it returns. Every queued line is
delivered even if the callback raises. If the native call failed, its error is
raised and the callback's exceptions are dropped; otherwise the callback's
first exception is re-raised after the last line. Lines logged by XGBoost's own
worker threads go to its default sink.

A callback may call @racketmodname[xgboost] itself. The lines those calls log
are delivered after the batch being delivered, in the order they were logged,
never from inside the callback's own invocation. Lines logged while those
lines are being delivered are dropped, so a callback that logs on every line
still returns. A thread that the callback starts is not part of this: its calls
deliver their own lines. So a callback must not wait for a thread whose own
calls always log: each of those lines starts another such thread, without end.

A parallel thread, one with @racket[#:pool], gets the lines of its own calls in
the same way. Capture assumes that one place at a time has a callback: to
unregister it ends the capture in all of them.
}
