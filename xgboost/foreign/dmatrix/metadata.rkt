#lang racket/base

;; DMatrix metadata: setting and getting float / uint / string-feature info
;; fields (label, weight, base_margin, group, feature_name, feature_type, …).

(require (only-in ffi/vector u32vector->list u32vector-length)
         "../array-interface.rkt"
         "../error.rkt"
         "../pointer.rkt"
         "../raw/dmatrix.rkt"
         "../structs.rkt")

(provide (struct-out contents)
         dmatrix-set-float-info!
         dmatrix-set-uint-info!
         dmatrix-set-info-from-interface!
         dmatrix-set-feature-info!
         dmatrix-get-float-info
         dmatrix-bounds-length
         dmatrix-contents
         dmatrix-derived
         dmatrix-float-info-length
         dmatrix-label-length
         dmatrix-state
         dmatrix-weight-length
         dmatrix-get-uint-info
         dmatrix-get-feature-info)

;; Other threads may use `h` at any time.  After the first count one may still find
;; the old margin, and before the second one may already find the new.  So, too, what
;; was derived is forgotten twice.
(define (set-info! who h field raw data)
  (define (note-change!)
    (case field
      [("base_margin")
       (set-dmatrix-impl-margin-changes! h (add1 (dmatrix-impl-margin-changes h)))]
      [("label" "weight" "group" "qid") (set-dmatrix-impl-derived! h (make-hasheq))]
      [else (void)])
    ((current-pointer-window-hook)))
  (define state (hash-ref (dmatrix-impl-derived h) 'state #f))
  (when (and state (member field '("label" "weight" "group" "qid")))
    (set-state-old! state (read-contents h)))
  (xgb-check who
             (begin
               (note-change!)
               (begin0 (raw h field data)
                       ((current-pointer-window-hook))
                       (note-change!)))))

(define (dmatrix-set-float-info! h field vals)
  (set-info! 'dmatrix-set-float-info! h field xgb-dmatrix-set-float-info/raw vals))

(define (dmatrix-set-uint-info! h field vals)
  (with-array-interfaces ([vals-json (u32-array-interface vals)])
    (set-info! 'dmatrix-set-uint-info!
               h
               field
               xgb-dmatrix-set-info-from-interface/raw
               vals-json)))

(define (dmatrix-set-info-from-interface! h field data-json)
  (set-info! 'dmatrix-set-info-from-interface!
             h
             field
             xgb-dmatrix-set-info-from-interface/raw
             data-json))

(define (dmatrix-set-feature-info! h field vals)
  (xgb-check 'dmatrix-set-feature-info!
             (xgb-dmatrix-set-str-feature-info/raw h field vals)))

(define (dmatrix-get-float-info h field)
  (xgb-check 'dmatrix-get-float-info
             (with-borrowed h ([(rc len ptr) (xgb-dmatrix-get-float-info/raw h field)])
               (values rc (and (= rc xgb-ok) (cblock->f32vector ptr len))))))

(define (dmatrix-float-info-length h field)
  (xgb-check 'dmatrix-get-float-info
             (with-borrowed h ([(rc len _ptr) (xgb-dmatrix-get-float-info/raw h field)])
               (values rc len))))

;; What `derive` makes of the labels, weights and queries, kept until one of them is set.  A
;; change while it runs leaves the result in a table that no later call looks into.
(define (dmatrix-derived h key derive)
  (define kept (dmatrix-impl-derived h))
  (define (derive!)
    (define derived (derive))
    (hash-set! kept key derived)
    derived)
  (hash-ref kept key derive!))

(define (dmatrix-label-length h)
  (dmatrix-derived h 'labels (lambda () (dmatrix-float-info-length h "label"))))

(define (dmatrix-weight-length h)
  (dmatrix-derived h 'weights (lambda () (dmatrix-float-info-length h "weight"))))

;; Of the running sums of the queries: 0 without queries.
(define (dmatrix-bounds-length h)
  (define (read)
    (xgb-check 'dmatrix-get-uint-info
               (with-borrowed h ([(rc len _ptr) (xgb-dmatrix-get-uint-info/raw h "group_ptr")])
                 (values rc len))))
  (dmatrix-derived h 'bounds read))

;; The running sums of the queries, of which data without them has one, the labels and the
;; weights.
(struct contents (bounds labels weights))

(define (read-contents h)
  (define bounds (dmatrix-get-uint-info h "group_ptr"))
  (contents (if (zero? (u32vector-length bounds))
                (list 0 (dmatrix-rows h))
                (u32vector->list bounds))
            (dmatrix-get-float-info h "label")
            (dmatrix-get-float-info h "weight")))

;; Stands for the contents of a DMatrix until one of them is set, and then has the old ones.
;; They are read only for a state in use.
(struct state ([old #:mutable]) #:authentic)

(define (dmatrix-state h)
  (dmatrix-derived h 'state (lambda () (state #f))))

;; #f if they changed while the state was made.
(define (dmatrix-contents h s)
  (if (eq? s (dmatrix-state h)) (read-contents h) (state-old s)))

(define (dmatrix-get-uint-info h field)
  (xgb-check 'dmatrix-get-uint-info
             (with-borrowed h ([(rc len ptr) (xgb-dmatrix-get-uint-info/raw h field)])
               (values rc (and (= rc xgb-ok) (cblock->u32vector ptr len))))))

(define (dmatrix-get-feature-info h field)
  (copy-nul-separated-result
   'dmatrix-get-feature-info
   (lambda (capacity buf)
     (xgb-dmatrix-get-str-feature-info/raw h field capacity buf))))
