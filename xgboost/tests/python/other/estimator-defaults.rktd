((xgboost "3.0.5")
 (regressor (labels 0 1 2 3 4 5) (sent ("objective" "reg:squarederror")) (rounds 100))
 (classifier-binary (labels 0 1 0 1 0 1) (sent ("objective" "binary:logistic")) (rounds 100))
 (classifier-multiclass
  (labels 0 1 2 0 1 2)
  (sent ("objective" "multi:softprob") ("num_class" 3))
  (rounds 100)))
