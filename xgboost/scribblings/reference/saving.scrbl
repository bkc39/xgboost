#lang scribble/manual

@(require "common.rkt")

@title[#:tag "reference-saving"]{Saving and Loading}

@section{Model IO}

@defproc[(save-model [booster booster?] [path path-string?]) void?]{
Saves @racket[booster] to @racket[path]. XGBoost chooses the model format from
the file extension.
}

@defproc[(load-model [path path-string?]) booster?]{
Loads a Booster from @racket[path], a JSON or UBJSON file or a pipe.

Load models from trusted sources only, here and with @racket[model-bytes->booster],
@racket[bytes->booster] and the @racket[#:from] of @racket[train]. A model that is cut off,
that has values nested more than 64 deep, or whose nodes, features, categories, outputs or
iterations are not in the model, raises @racket[exn:fail:contract]. Other damage can
change the predictions or, seldom, still end the process.
}

@defproc[(booster->model-bytes [booster booster?]
                               [#:format format (or/c "json" "ubj") "ubj"])
         bytes?]{
Serializes @racket[booster] to bytes in JSON or UBJSON format. For the full
training state, see @racket[booster->bytes].
}

@defproc[(model-bytes->booster [data bytes?]) booster?]{
Loads a Booster from bytes produced by @racket[booster->model-bytes].
}

@section{Booster Snapshots}

@racket[save-model] / @racket[load-model] persist only the trained tree
ensemble. A snapshot also has the parameters, but not the state of the random
numbers: a restored Booster trains on as the original would only if the
training draws no random samples.

@defproc[(booster->bytes [booster booster?]) bytes?]{
Serializes the trees, the attributes and the parameters of @racket[booster].
}

@defproc[(bytes->booster [data bytes?]) booster?]{
Reconstructs a Booster from bytes produced by @racket[booster->bytes]. The
restored Booster has an empty DMatrix cache; pass training data explicitly
to @racket[booster-update-one-iter!] when resuming.
}
