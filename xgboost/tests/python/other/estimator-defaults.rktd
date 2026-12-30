((xgboost "3.5.0")
 (regressor (labels 0 1 2 3 4 5) (sent ("objective" "reg:squarederror")) (rounds 100))
 (classifier-binary (labels 0 1 0 1 0 1) (sent ("objective" "binary:logistic")) (rounds 100))
 (classifier-multiclass
  (labels 0 1 2 0 1 2)
  (sent ("objective" "multi:softprob") ("num_class" 3))
  (rounds 100))
 (classifier-two-labels
  (labels (0 1) (1 0) (0 0) (1 1) (0 1) (1 0))
  (sent ("objective" "binary:logistic"))
  (rounds 100))
 (regressor-two-targets
  (labels (0 1) (1 2) (2 3) (3 4) (4 5) (5 6))
  (sent ("objective" "reg:squarederror"))
  (rounds 100))
 (ranker (labels 0 1 2 0 1 2) (sent ("objective" "rank:ndcg")) (rounds 100))
 (forest-regressor
  (labels 0 1 2 3 4 5)
  (sent
   ("colsample_bynode" 0.8)
   ("learning_rate" 1.0)
   ("reg_lambda" 1e-05)
   ("subsample" 0.8)
   ("objective" "reg:squarederror")
   ("num_parallel_tree" 100))
  (rounds 1))
 (forest-binary
  (labels 0 1 0 1 0 1)
  (sent
   ("colsample_bynode" 0.8)
   ("learning_rate" 1.0)
   ("reg_lambda" 1e-05)
   ("subsample" 0.8)
   ("objective" "binary:logistic")
   ("num_parallel_tree" 100))
  (rounds 1))
 (forest-multiclass
  (labels 0 1 2 0 1 2)
  (sent
   ("colsample_bynode" 0.8)
   ("learning_rate" 1.0)
   ("reg_lambda" 1e-05)
   ("subsample" 0.8)
   ("objective" "multi:softprob")
   ("num_parallel_tree" 100)
   ("num_class" 3))
  (rounds 1)))
