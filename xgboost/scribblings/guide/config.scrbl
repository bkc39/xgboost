#lang scribble/manual

@(require scribble/example
          "../utils.rkt"
          (for-label datasets/core
                     racket/base
                     "../../main.rkt"))

@(define ev (make-xgboost-eval))

@title[#:tag "config"]{Process Settings and the GPU}

@section[#:tag '("version" "Version_and_build_information")]{The version}

@racket[xgboost-version] is the version of the XGBoost library that is loaded, and
@racket[xgboost-build-info] tells how it was built, as JSON:

@examples[#:eval ev #:label #f
(require xgboost)

(xgboost-version)
(define build (xgboost-build-info))
]

@section[#:tag '("global-settings" "Process-global_configuration" "ex-global-apis")]{Settings for the process}

A few settings, such as @tt{verbosity}, hold for all models of the process. They are read and
written as JSON. This turns XGBoost's messages off for a while:

@examples[#:eval ev #:label #f
(define saved (xgboost-global-config))
(xgboost-set-global-config! "{\"verbosity\": 0}")
(xgboost-set-global-config! saved)
]

@racket[xgboost-register-log-callback!] gives the messages to a procedure instead of the
standard error port, and @racket[#f] ends that. Here XGBoost warns of a parameter that it
does not know, since @tt{max_dept} should be @tt{max_depth}:

@examples[#:eval ev #:label #f
(require datasets/core)

(define messages '())
(xgboost-register-log-callback!
 (lambda (message) (set! messages (cons message messages))))

(void (xgb-regressor-fit (load-dataset-table 'diabetes) "response"
                         #:params '((max-dept . 3))))
(xgboost-register-log-callback! #f)
(length messages)
]

A fit asks XGBoost for this check. For @racket[train] and @racket[cv], add
@racket[(validate-parameters . #t)] to @racket[#:params].

@section[#:tag "gpu-training"]{Training on a GPU}

With the CUDA build of XGBoost, the parameter @tt{device} trains on an NVIDIA GPU:

@racketblock[
(train dtrain #:rounds 50 #:params '((device . "cuda")))
(xgb-regressor-fit X y #:device "cuda")
]

On x86_64 Linux, @exec{raco pkg install xgboost} asks the NVIDIA driver for a GPU, and if
there is one it downloads that build (104 MB, and 162 MB on disk) from PyPI. It needs a
driver that supports CUDA 12.0 or later (525.60.13), glibc 2.28 or later, and no CUDA
toolkit, and has code for GPUs of compute capability 7.0 or later (Volta, 2017). If the
download fails, the install says why, and the CPU build works. For a GPU or a driver added
later, run

@commandline{racket -l- xgboost/fetch-cuda}

@racket[cuda-available?] says which build is loaded, not whether the machine has a GPU.
Without one, both builds warn about @racket["cuda"] and train on the CPU.

From then on every program loads the CUDA build, also one that trains on the CPU. At its
first DMatrix that build starts the GPU, which takes some of its memory, and hangs if the
driver does. The environment variable @envvar{XGBOOST_DEVICE}
decides otherwise:

@itemlist[
 @item{@litchar{cpu}: a program loads the CPU build, and the install downloads nothing.}
 @item{@litchar{cuda}: the install downloads the CUDA build without looking for a GPU, as
       to prepare an image for another machine.}]

A CUDA build of another version of XGBoost than the native package's is not loaded, and a
warning says how to update them.

@section[#:tag "native-library"]{Another build of the library}

To use another build of the native library, set @envvar{XGBOOST_NATIVE_LIB_PATH} to a
directory whose @filepath{lib} holds @tt{libxgbcompat}. The library that comes with this
package uses the system's @tt{libstdc++}, or its own copy where Racket finds none.

A program made with @exec{raco exe} and @exec{raco distribute} carries the CPU build, never
uses a downloaded CUDA build, and obeys the variable too. It does not carry the library of
@tt{polars}, whose manual says how to supply it.

@(close-xgboost-eval ev)
