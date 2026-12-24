#lang scribble/manual

@(require (for-label racket/base
                     racket/contract
                     "../../main.rkt"))

@title[#:tag "config"]{Global Configuration, Snapshots, and GPU}

@section{Version and build information}

@racket[xgboost-version] returns the linked XGBoost version string, and
@racket[xgboost-build-info] returns the build configuration as JSON (compiler
flags, CUDA support, and so on):

@racketblock[
(require xgboost)

(xgboost-version)      (code:comment "e.g. \"2.1.0\"")
(xgboost-build-info)   (code:comment "JSON string")
]

@section{Process-global configuration}

XGBoost keeps some settings at process scope. Read and write them as JSON with
@racket[xgboost-get-global-config] and @racket[xgboost-set-global-config!]. A
common pattern is to save, change, then restore around a region of code:

@racketblock[
(define saved (xgboost-get-global-config))
(dynamic-wind
  void
  (lambda ()
    (xgboost-set-global-config! "{\"verbosity\":0}")
    (code:comment "... quiet work ...")
    (void))
  (lambda ()
    (xgboost-set-global-config! saved)))
]

@racket[xgboost-register-log-callback!] installs a process-global callback that
receives XGBoost's log messages as strings. Because it is process-global, treat
it as shared mutable state.

@section{Full-state snapshots}

@racket[save-model] persists only the trained trees. A @deftech{snapshot}
additionally captures XGBoost's internal training caches, so a restored booster
can resume per-iteration updates in lockstep with the original.
@racket[booster->bytes] serializes that full state and @racket[bytes->booster]
reconstructs it:

@racketblock[
(train-rounds! booster dtrain 0 5)            (code:comment "train 5 rounds")

(define snapshot (booster->bytes booster))
(define restored (bytes->booster snapshot))

(code:comment "both continue identically from round 5")
(train-rounds! booster  dtrain 5 5)
(train-rounds! restored dtrain 5 5)
]

A booster restored from a snapshot has an empty DMatrix cache, so pass the
training data explicitly when you resume with @racket[booster-update-one-iter!].

@section[#:tag "gpu-training"]{GPU training}

With the CUDA build of XGBoost, setting @racket["device"] to @racket["cuda"]
trains on the GPU:

@racketblock[
(train dtrain
       #:params '((device . "cuda"))
       #:objective "reg:squarederror"
       #:rounds 50)
]

On x86_64 Linux, @exec{raco pkg install xgboost} asks the NVIDIA driver for a
GPU, and if there is one it downloads the CUDA build (95 MB, and 183 MB on disk)
from PyPI. That needs a driver that supports CUDA 12.0 or later (525.60.13), glibc
2.27 or later, and no CUDA toolkit. If the download fails, the install says why
and leaves the CPU build in use. For a GPU or a driver added later, run

@commandline{racket -l- xgboost/fetch-cuda}

Once it is there, every program loads the CUDA build, also one that trains on the
CPU only. At its first DMatrix that build starts the GPU, which takes about 0.3
seconds and 260 MiB of GPU memory, and hangs if the driver does. To avoid it, run the
program with @envvar{XGBOOST_DEVICE} set to @litchar{cpu}.

The environment variable @envvar{XGBOOST_DEVICE} overrides the choice:

@itemlist[
 @item{@litchar{cpu}: the install looks for no GPU and downloads nothing, and a
       CUDA build that is already there is not loaded.}
 @item{@litchar{cuda}: the install downloads the CUDA build without looking for a
       GPU, as when it prepares an image for another machine.}]

A CUDA build of another XGBoost version than the native package's is not loaded, and a
warning says how to update them.

@racket[cuda-available?] says which build is loaded, not whether the machine has
a GPU. Without one, both builds warn about @racket["cuda"] and train on the CPU.
