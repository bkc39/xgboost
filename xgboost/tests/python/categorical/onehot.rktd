((case "onehot")
 (xgboost "3.0.5")
 (params
  ("max_depth" 3)
  ("min_child_weight" 3.5)
  ("objective" "reg:squarederror")
  ("max_cat_to_onehot" 5)
  ("nthread" 1)
  ("seed" 0))
 (rounds 6)
 (labels 2.681 3.503 4.382 3.199 1.575 1.296 1.264 2.046 3.208 3.173 1.721 -2.089 3.685 3.863
  -0.586 3.866 1.719 3.895 4.061 -1.042 1.077 3.271 2.275 2.468 1.58 -0.42 3.763 2.504 1.75 2.762
  3.974 3.212 1.467 -1.073 1.357 3.372 2.273 2.498 4.638 1.501 2.275 2.701 1.569 2.292 3.202 1.176
  3.853 2.703 2.581 2.301 3.426 2.897 4.285 -1.234 3.146 -0.971 2.665 2.341 -0.509 2.936 2.635
  3.361 2.098 1.433 -0.471 1.226 3.083 3.47 1.923 3.889 1.671 1.12 1.129 4.091 4.07 -1.376 2.373
  -0.725 5.079 3.395 2.433 3.475 3.084 3.577 4.106 2.268 3.171 2.856 2.208 0.892 2.53 -0.979 2.971
  2.221 2.773 1.757 2.619 1.522 2.181 2.588 2.152 2.278 1.929 2.287 2.155 0.138 1.55 0.508 3.769
  1.319 2.864 3.061 0.119 4.714 -0.033 2.766 3.057 3.517 3.314 1.222 4.596 1.471 -0.583 1.828 -1.26
  2.094 3.192 3.111 -1.081 1.405 -0.204 2.665 -1.195 2.503 3.648 -0.351 1.276 2.883 2.775 2.953
  3.448 3.013 2.548 -1.496 2.076 3.951 3.692 -1.879 2.467 3.986)
 (train
  ("color" "red" "blue" "Zinc" "10" "9" "" "" "" "10" "red" "blue" "\u00e9" "Zinc" "blue" "\u00e9"
   "red" "blue" "Zinc" "Zinc" "\u00e9" "10" "red" "blue" "" "9" "\u00e9" "Zinc" "" "red" "red"
   "red" "10" "" "\u00e9" "" "Zinc" "" "9" "Zinc" "9" "9" "" "" "" "" "blue" "Zinc" "blue" "10"
   "blue" "red" "9" "Zinc" "\u00e9" "red" "\u00e9" "9" "blue" "\u00e9" "blue" "red" "blue" "blue"
   "9" "\u00e9" "" "blue" "red" "red" "Zinc" "9" "9" "9" "Zinc" "red" "\u00e9" "" "\u00e9" "Zinc"
   "9" "blue" "blue" "10" "9" "red" "blue" "Zinc" "9" "red" "9" "9" "\u00e9" "10" "10" "blue"
   "blue" "" "" "9" "red" "9" "red" "9" "10" "red" "\u00e9" "" "" "blue" "9" "blue" "10" "\u00e9"
   "Zinc" "\u00e9" "red" "blue" "10" "red" "" "Zinc" "9" "\u00e9" "10" "\u00e9" "" "blue" "blue"
   "\u00e9" "9" "\u00e9" "blue" "\u00e9" "10" "red" "\u00e9" "" "9" "blue" "" "Zinc" "blue" "red"
   "\u00e9" "9" "Zinc" "Zinc" "\u00e9" "10" "Zinc")
  ("shape" "ring" "cube" "ring" "cube" "cone" "cone" "cone" "ring" "cube" "cone" "cone" "ring"
   "cone" "cube" "ring" "cube" "ring" "ring" "cone" "cone" "cone" "cube" "cone" "cone" "ring"
   "ring" "ring" "cube" "cube" "ring" "cube" "cone" "cone" "ring" "cone" "ring" "cube" "cube"
   "ring" "ring" "cube" "cube" "ring" "cube" "cube" "ring" "ring" "cone" "cube" "ring" "cone"
   "cube" "cube" "cone" "ring" "ring" "cube" "ring" "cone" "cube" "cone" "cube" "cone" "ring"
   "ring" "cone" "ring" "ring" "cone" "ring" "ring" "ring" "ring" "cone" "cube" "ring" "ring"
   "cone" "cube" "cube" "ring" "cube" "cube" "cube" "cube" "cone" "ring" "cube" "cone" "cone"
   "cube" "ring" "cone" "ring" "cone" "cone" "cube" "ring" "cone" "ring" "cone" "ring" "cone"
   "ring" "cone" "cube" "cone" "ring" "cube" "ring" "cube" "cube" "cube" "ring" "cube" "ring"
   "cone" "cube" "cone" "ring" "cone" "ring" "ring" "cone" "cone" "ring" "cube" "cube" "ring"
   "cone" "cone" "cube" "ring" "cone" "cube" "cube" "cone" "cube" "cube" "cube" "cone" "cube"
   "ring" "cone" "cone" "ring" "cone" "ring" "cube" "ring"))
 (categories ("color" "" "10" "9" "Zinc" "blue" "red" "\u00e9") ("shape" "cone" "cube" "ring"))
 (test
  ("color" "" "\u00e9" "red" "" "" "" "" "Zinc" "Zinc" "red" "10" "\u00e9")
  ("shape" "ring" "cone" "ring" "ring" "ring" "ring" "ring" "ring" "cube" "ring" "ring" "cone"))
 (predictions 1.6854866743087769 -0.5714349746704102 2.741410255432129 1.6854866743087769
  1.6854866743087769 1.6854866743087769 1.6854866743087769 3.624427556991577 3.8047728538513184
  2.741410255432129 2.2981979846954346 -0.5714349746704102)
 (unseen
  ("color" "mauve" "\u00e9" "red" "" "" "" "" "Zinc" "Zinc" "red" "10" "Red")
  ("shape" "ring" "cone" "ring" "ring" "ring" "ring" "ring" "ring" "cube" "ring" "ring" "cone"))
 (unseen-as-missing 3.624427556991577 -0.5714349746704102 2.741410255432129 1.6854866743087769
  1.6854866743087769 1.6854866743087769 1.6854866743087769 3.624427556991577 3.8047728538513184
  2.741410255432129 2.2981979846954346 3.624427556991577))
