#lang racket/base

;; The metadata of a DMatrix, and constructors that take it as keywords.

(require (for-syntax racket/base)
         ffi/vector
         (only-in racket/match match-define)
         syntax/parse/define
         (prefix-in foreign: "../foreign.rkt")
         "input.rkt"
         "row-values.rkt")

(provide (struct-out creation)
         define-constructor
         set-integers!
         set-labels!
         set-margins!
         set-row-values!
         then-metadata)

(define (set-floats! dm field values)
  (unless (zero? (f32vector-length values))
    (foreign:dmatrix-set-float-info! dm field values)))

(define (set-row-values! s dm field v X accept)
  (set-floats! dm field (row-values->f32vector s v X accept)))

(define (set-margins! s dm v X)
  (set-floats! dm "base_margin" (margins->f32vector s v X)))

(define (set-labels! s dm v X)
  (set-floats! dm "label" (labels->f32vector s v X)))

(define (set-integers! s dm field v X #:nondecreasing? [nondecreasing? #f])
  (define values (row-values->u32vector s v X #:nondecreasing? nondecreasing?))
  (unless (zero? (u32vector-length values))
    (foreign:dmatrix-set-uint-info! dm field values)))

(define (check-column-names s names)
  (for ([name (in-list names)])
    (define problem (name-problem name))
    (when problem
      (refuse s (string-append "has a column whose name " problem ", which XGBoost does not allow")
              "column" name))))

;; make: a procedure that returns the DMatrix, called with one that sets the metadata of a
;; DMatrix; names, types: those that hold unless the keywords give others, or #f.
(struct creation (make names types))

;; Defines a function that creates a DMatrix with the metadata of its keywords. `s` is
;; bound to the subject of errors about the matrix, which are of the argument `about`,
;; and `types` to the value of #:feature-types. With #:columns-of, the keywords may name
;; columns of `X`, and `used` is bound to those.
;;
;; `create` gives a `creation`.
(define-syntax-parse-rule (define-constructor (name:id formal ...) ;; noqa
                            #:subject (s:id about:str)
                            #:feature-types types:id
                            (~optional (~seq #:columns-of X:expr used:id))
                            create:expr ...+)
  (define (name formal ... ;; noqa
                #:subject [s (subject 'name about '())]
                #:labels [labels #f]
                #:weights [weights #f]
                #:base-margin [base-margin #f]
                #:group [group #f]
                #:qid [qid #f]
                #:label-lower-bound [lower #f]
                #:label-upper-bound [upper #f]
                #:feature-names [names #f]
                #:feature-types [types #f]
                #:feature-weights [feature-weights #f])
    (match-define (creation make own-names own-types)
      (let ((~? (~@ [used (used-columns #:labels labels weights base-margin qid lower upper)]))) ;; noqa
        create ...))
    (define data (~? X #f))
    (define (argument keyword)
      (struct-copy subject s [what keyword]))
    (define (set-metadata! dm)
      (define (set-when! keyword field v accept)
        (when v
          (set-row-values! (argument keyword) dm field v data accept)))
      (when labels
        (set-labels! (argument "#:labels") dm labels data))
      (when group
        (set-integers! (argument "#:group") dm "group" group data))
      (when qid
        (set-integers! (argument "#:qid") dm "qid" qid data #:nondecreasing? #t))
      (set-when! "#:weights" "weight" weights 'nonnegative)
      (when base-margin
        (set-margins! (argument "#:base-margin") dm base-margin data))
      (set-when! "#:label-lower-bound" "label_lower_bound" lower 'bound)
      (set-when! "#:label-upper-bound" "label_upper_bound" upper 'bound)
      (set-when! "#:feature-weights" "feature_weights" feature-weights 'nonnegative)
      (for ([field (in-list '("feature_name" "feature_type"))]
            [info (in-list (list (or names own-names) (or types own-types)))]
            #:when info)
        (foreign:dmatrix-set-feature-info! dm field info)))
    (when (and own-names (not names))
      (check-column-names s own-names))
    (make set-metadata!)))

;; Creates the DMatrix with `create`, and then sets its metadata.
(define-syntax-parse-rule (then-metadata (~optional (~seq #:names names:expr #:types types:expr)) ;; noqa
                                         create:expr ...+) ;; noqa
  (creation (lambda (set-metadata!)
              (define dm (let () create ...))
              (set-metadata! dm)
              dm)
            (~? names #f)
            (~? types #f)))
