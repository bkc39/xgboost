((xgboost "3.5.0")
 (rows
  (2.0 0.0)
  (1.0 7.0)
  (0.0 14.0)
  (+nan.0 5.0)
  (2.0 12.0)
  (1.0 3.0)
  (0.0 10.0)
  (+nan.0 1.0)
  (2.0 8.0)
  (1.0 15.0)
  (0.0 6.0)
  (+nan.0 13.0)
  (2.0 4.0)
  (1.0 11.0)
  (0.0 2.0)
  (+nan.0 9.0))
 (labels 0.0 5.0 10.0 4.0 9.0 3.0 8.0 2.0 7.0 1.0 6.0 0.0 5.0 10.0 4.0 9.0)
 (predictions 2.7068748474121094 6.2497968673706055 5.204602241516113 5.299147605895996
  6.2497968673706055 4.20823860168457 6.2497968673706055 3.606874942779541 6.2497968673706055
  3.513693332672119 6.2497968673706055 5.204602241516113 5.299147605895996 6.2497968673706055
  4.20823860168457 6.2497968673706055)
 (model
  "{\"learner\":{\"attributes\":{},\"feature_names\":[\"color\",\"size\"],\"feature_types\":[\"c\",\"float\"],\"gradient_booster\":{\"model\":{\"cats\":{\"enc\":[{\"offsets\":[0,4,9,12],\"utf8_bytes\":[98,108,117,101,103,114,101,101,110,114,101,100]},{\"offsets\":[],\"utf8_bytes\":[]}],\"feature_segments\":[0,3,3],\"sorted_idx\":[0,1,2]},\"gbtree_model_param\":{\"num_parallel_tree\":\"1\",\"num_trees\":\"2\"},\"iteration_indptr\":[0,1,2],\"tree_info\":[0,0],\"trees\":[{\"base_weights\":[-0E0,-2.9375E0,9.791667E-1,-2.1875E0,-5.1875E0,1.4488636E0,-4.1875E0],\"categories\":[2],\"categories_nodes\":[1],\"categories_segments\":[0],\"categories_sizes\":[1],\"default_left\":[0,1,0,0,0,0,0],\"id\":0,\"left_children\":[1,3,5,-1,-1,-1,-1],\"loss_changes\":[4.6020832E1,6.75E0,2.9121212E1,0E0,0E0,0E0,0E0],\"parents\":[2147483647,0,0,1,1,2,2],\"right_children\":[2,4,6,-1,-1,-1,-1],\"split_conditions\":[4E0,1E-45,1.5E1,-6.5625E-1,-1.5562501E0,4.346591E-1,-1.25625E0],\"split_indices\":[1,0,1,0,0,0,0],\"split_type\":[0,1,0,0,0,0,0],\"sum_hessian\":[1.6E1,4E0,1.2E1,3E0,1E0,1.1E1,1E0],\"tree_param\":{\"num_deleted\":\"0\",\"num_feature\":\"2\",\"num_nodes\":\"7\",\"size_leaf_vector\":\"1\"}},{\"base_weights\":[5.9604645E-8,-1.7448863E0,1.0469319E0,-3.08125E0,-1.0767045E0,2.0921266E0,-1.3918561E0],\"categories\":[],\"categories_nodes\":[],\"categories_segments\":[],\"categories_sizes\":[],\"default_left\":[0,0,0,0,0,0,0],\"id\":1,\"left_children\":[1,3,5,-1,-1,-1,-1],\"loss_changes\":[2.9228434E1,5.357603E0,2.5490086E1,0E0,0E0,0E0,0E0],\"parents\":[2147483647,0,0,1,1,2,2],\"right_children\":[2,4,6,-1,-1,-1,-1],\"split_conditions\":[6E0,2E0,1.3E1,-9.24375E-1,-3.2301137E-1,6.27638E-1,-4.1755685E-1],\"split_indices\":[1,1,1,0,0,0,0],\"split_type\":[0,0,0,0,0,0,0],\"sum_hessian\":[1.6E1,6E0,1E1,2E0,4E0,7E0,3E0],\"tree_param\":{\"num_deleted\":\"0\",\"num_feature\":\"2\",\"num_nodes\":\"7\",\"size_leaf_vector\":\"1\"}}]},\"name\":\"gbtree\"},\"learner_model_param\":{\"base_score\":\"[5.1875E0]\",\"boost_from_average\":\"1\",\"num_class\":\"0\",\"num_feature\":\"2\",\"num_target\":\"1\"},\"objective\":{\"name\":\"reg:squarederror\"}},\"version\":[3,5,0]}"))
