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

On x86_64 Linux, @exec{raco pkg install xgboost} asks the NVIDIA driver for its version and
its GPUs, and downloads the build that fits from PyPI:

@tabular[#:style 'boxed
         #:column-properties '(left left left left)
         #:row-properties '(bottom-border ())
 (list
  (list @bold{Build} @bold{NVIDIA driver} @bold{Compute capability of the GPU} @bold{Download})
  (list "CUDA 13" "580 or later" "7.5 (Turing) or later" "65 MB, 96 MB on disk")
  (list "CUDA 12" "525 or later" "7.0 (Volta) or later" "104 MB, 164 MB on disk")
  (list "CPU" "any other" "any other, as Pascal and Maxwell" "none"))]

Where both fit, the install takes CUDA 13. The CUDA builds need glibc 2.28 or later and no CUDA
toolkit. If there is a GPU but no build for it, or the download fails, the install says why,
and the CPU build works.

GPUs older than Volta are ignored. If any other GPU is a Volta, the install takes CUDA 12. If
the first GPU is one that is ignored, train on a later one, as @racket["cuda:1"]. If
@envvar{CUDA_VISIBLE_DEVICES} is set at the install, only the GPUs that it names are considered.

After a failed download, or a change of the GPU or the driver, run this. It downloads nothing
if the build that is there works:

@commandline{racket -l- xgboost/fetch-cuda}

@racket[cuda-available?] says whether a CUDA build is loaded, not whether the machine has a
GPU. Without one, every build warns about @racket["cuda"] and trains on the CPU.

Every program loads the CUDA build that is installed, also one that trains on the CPU. If
the driver is too old for it, the program loads the CPU build and says so. If both CUDA
builds are installed, a program loads CUDA 12. At its first DMatrix a CUDA build starts the
GPU, which takes some of its memory, and hangs if the driver does.

The environment variable @envvar{XGBOOST_DEVICE} decides otherwise, for the install, for
@exec{fetch-cuda} and for programs:

@itemlist[
 @item{@litchar{cpu}: a program loads the CPU build, and the install downloads nothing.}
 @item{@litchar{cuda12} or @litchar{cuda13}: that CUDA build and no other, without a question
       to the driver before the download.}
 @item{@litchar{cuda}: the build that fits. Where no GPU answers, as when you prepare an image
       for another machine, it is CUDA 12, unless a build is there that the driver, if any,
       can run. For a program it changes nothing.}]

A CUDA build of another version of XGBoost than the native package's is not loaded, and a
warning says how to update them. A build that an older version of this package downloaded
stays on the disk: the install says once where it is, and you can delete it.

@section[#:tag "native-library"]{Another build of the library}

To use another build of the native library, set @envvar{XGBOOST_NATIVE_LIB_PATH} to a
directory whose @filepath{lib} holds @tt{libxgbcompat}. The library that comes with this
package uses the system's @tt{libstdc++}, or its own copy where Racket finds none.

A program made with @exec{raco exe} and @exec{raco distribute} carries the CPU build, never
uses a downloaded CUDA build, and obeys the variable too. It does not carry the library of
@tt{polars}, whose manual says how to supply it.

@(close-xgboost-eval ev)
