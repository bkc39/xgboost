#lang racket/base

;; DMatrix metadata: setting and getting float / uint / string-feature info
;; fields (label, weight, base_margin, group, feature_name, feature_type, …).

(require "../array-interface.rkt"
         "../error.rkt"
         "../pointer.rkt"
         "../raw/dmatrix.rkt")

(provide dmatrix-set-float-info!
         dmatrix-set-uint-info!
         dmatrix-set-info-from-interface!
         dmatrix-set-feature-info!
         dmatrix-get-float-info
         dmatrix-get-uint-info
         dmatrix-get-feature-info)

(define (dmatrix-set-float-info! h field vals)
  (xgb-check 'dmatrix-set-float-info!
             (xgb-dmatrix-set-float-info/raw h field vals)))

(define (dmatrix-set-uint-info! h field vals)
  (with-array-interfaces ([vals-json (u32-array-interface vals)])
    (xgb-check 'dmatrix-set-uint-info!
               (xgb-dmatrix-set-info-from-interface/raw h field vals-json))))

(define (dmatrix-set-info-from-interface! h field data-json)
  (xgb-check 'dmatrix-set-info-from-interface!
             (xgb-dmatrix-set-info-from-interface/raw h field data-json)))

(define (dmatrix-set-feature-info! h field vals)
  (xgb-check 'dmatrix-set-feature-info!
             (xgb-dmatrix-set-str-feature-info/raw h field vals)))

(define (dmatrix-get-float-info h field)
  (xgb-check 'dmatrix-get-float-info
             (with-borrowed h ([(rc len ptr) (xgb-dmatrix-get-float-info/raw h field)])
               (values rc (and (= rc xgb-ok) (cblock->f32vector ptr len))))))

(define (dmatrix-get-uint-info h field)
  (xgb-check 'dmatrix-get-uint-info
             (with-borrowed h ([(rc len ptr) (xgb-dmatrix-get-uint-info/raw h field)])
               (values rc (and (= rc xgb-ok) (cblock->u32vector ptr len))))))

(define (dmatrix-get-feature-info h field)
  (copy-nul-separated-result
   'dmatrix-get-feature-info
   (lambda (capacity buf)
     (xgb-dmatrix-get-str-feature-info/raw h field capacity buf))))
