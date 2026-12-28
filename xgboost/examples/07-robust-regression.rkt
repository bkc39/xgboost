#lang scribble/lp2

@(require (for-label datasets/core
                     racket/base
                     racket/list
                     xgboost))

@section[#:tag "ex-robust-regression"]{Labels with outliers}

@margin-note{Source: @filepath{xgboost/examples/07-robust-regression.rkt}}

The squared error lets a few wrong labels pull a model away from all the others. The absolute
error does not. To see that, this program multiplies every tenth training label of the patients
of @secref["ex-regressor"] by 5. The labels of the test stay as they are:

@chunk[<*>
(require datasets/core
         racket/list
         xgboost)

(provide mean-error patients)

(define patients (dmatrix (load-dataset-table 'diabetes) #:labels "response"))
(define-values (test-rows training-rows)
  (partition (lambda (row) (zero? (modulo row 5)))
             (range (dmatrix-rows patients))))
(define dtest (dmatrix-slice patients test-rows))
(define dtrain (dmatrix-slice patients training-rows))

(dmatrix-set-label! dtrain
                    (for/list ([label (in-list (dmatrix-label dtrain))]
                               [row (in-naturals)])
                      (if (zero? (modulo row 10)) (* 5 label) label)))]

The mean error of the first model is the larger one:

@chunk[<*>
(define (mean values)
  (/ (apply + values) (length values)))

(define (mean-error objective . params)
  (define model
    (train dtrain
           #:objective objective
           #:rounds 100
           #:max-depth 3
           #:eta 0.1
           #:params params))
  (mean (map (compose1 abs -) (predict model dtest) (dmatrix-label dtest))))

(printf "trained on the squared error: ~a\n" (mean-error "reg:squarederror"))
(printf "trained on the absolute error: ~a\n" (mean-error "reg:absoluteerror"))]

The Huber loss is squared for errors well below @tt{huber_slope}, and absolute for errors well
above. The slope must fit the size of the labels, and the true ones go up to 346 here:

@chunk[<*>
(printf "trained on the Huber loss: ~a\n"
        (mean-error "reg:pseudohubererror" '(huber_slope . 100)))]
