#include "xgbcompat/c_api.h"

int xgbcompat_c_api_header_smoke(void) {
  const uint64_t indptr[1] = {0};
  uint64_t shape[XGB_MAX_PREDICTION_DIM];
  uint64_t dim = 0;
  xgb_dmatrix_free(xgb_proxy_dmatrix_create());
  return xgb_dmatrix_create_from_csr(indptr, 1, NULL, NULL, 0, 1, NULL) ==
             NULL &&
         xgb_dmatrix_create_from_csc(indptr, 1, NULL, NULL, 0, 1, NULL) ==
             NULL &&
         xgb_booster_train_one_iter(NULL, NULL, 0, NULL, NULL, 0, 1) == 1 &&
         xgb_booster_predict(NULL, XGB_OUTPUT_LEAF, 0, 0, NULL, 0, 0, NULL,
                             shape, &dim) == 1 &&
         xgb_booster_refresh_predictions(NULL, NULL) == 1 &&
         xgb_booster_predict_from_dense(NULL, XGB_OUTPUT_VALUE, 0, 0, NULL, 0,
                                        0, 0.0f, NULL, 0, 0, NULL, shape,
                                        &dim) == 1 &&
         xgb_booster_predict_from_csr(NULL, XGB_OUTPUT_VALUE, 0, 0, indptr, 1,
                                      NULL, NULL, 0, 1, 0.0f, NULL, 0, 0, NULL,
                                      shape, &dim) == 1 &&
         xgb_dmatrix_create_from_columns(NULL, 0, 0, NULL) == NULL &&
         xgb_quantile_dmatrix_create_from_dense(NULL, NULL, NULL, 0, 1, NULL) ==
             NULL &&
         xgb_quantile_dmatrix_create_from_csr(NULL, NULL, indptr, 1, NULL, NULL,
                                              0, 1, NULL) == NULL &&
         xgb_quantile_dmatrix_create_from_csc(NULL, NULL, indptr, 1, NULL, NULL,
                                              0, 1, NULL) == NULL &&
         xgb_quantile_dmatrix_create_from_columns(NULL, NULL, NULL, 0, 0,
                                                  NULL) == NULL &&
         xgb_booster_predict_from_columns(NULL, XGB_OUTPUT_VALUE, 0, 0, NULL, 0,
                                          0, 0.0f, NULL, 0, 0, NULL, shape,
                                          &dim) == 1 &&
         xgb_booster_find_split_in_bin(NULL, 0, 0, NULL, NULL, NULL, NULL) == 1;
}
