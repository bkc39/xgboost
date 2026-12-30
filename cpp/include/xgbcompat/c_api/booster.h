#pragma once

#include <stddef.h>
#include <stdint.h>

#include "xgbcompat/c_api/dmatrix.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle for an XGBoost Booster.  Same lifetime contract as the
 * DMatrix family: every successful create must be paired with exactly one
 * free; errors land in the thread-local `xgb_last_error()` buffer. */
typedef void* xgb_booster_t;

/* Create a booster, optionally seeding it with cache DMatrices used for
 * histogram construction.  `cache` may be NULL when `cache_len == 0`.
 * Returns NULL on failure. */
xgb_booster_t xgb_booster_create(const xgb_dmatrix_t* cache, size_t cache_len);

/* Release a booster.  Safe to call on NULL.  Returns 0 on success,
 * non-zero on failure (check `xgb_last_error()`). */
int xgb_booster_free(xgb_booster_t handle);

/* Release training caches held by a booster. */
int xgb_booster_reset(xgb_booster_t handle);

/* Slice boosted rounds from a booster into a new booster, which does not refer
 * to the old one. */
xgb_booster_t xgb_booster_slice(xgb_booster_t handle, int begin_layer,
                                int end_layer, int step);

/* Query booster structure. */
int xgb_booster_boosted_rounds(xgb_booster_t handle, int* out_rounds);
int xgb_booster_num_feature(xgb_booster_t handle, uint64_t* out_features);

/* Set a (string-valued) booster parameter, e.g. ("objective",
 * "reg:squarederror") or ("max_depth", "6"). */
int xgb_booster_set_param(xgb_booster_t handle, const char* key,
                          const char* value);

/* Sets every parameter of the JSON object {"params": [[name, value], ...]},
 * where both are strings, at once.  XGBoost checks an objective with each call,
 * so "multi:softprob" is an error in a call of its own, without its
 * "num_class". */
int xgb_booster_set_params(xgb_booster_t handle, const char* params);

/* Run one boosting round on `dtrain` at iteration `iter`. */
int xgb_booster_update_one_iter(xgb_booster_t handle, int iter,
                                xgb_dmatrix_t dtrain);

/* Run one custom-objective boosting round.  `grad` and `hess` hold
 * `nrow * n_outputs` floats each, row by row. */
int xgb_booster_train_one_iter(xgb_booster_t handle, xgb_dmatrix_t dtrain,
                               int iter, const float* grad, const float* hess,
                               uint64_t nrow, uint64_t n_outputs);

/* The most dimensions that a prediction has. */
#define XGB_MAX_PREDICTION_DIM 4

/* What a prediction holds, with XGBoost's numbers.  5 was approximate
 * interactions, which XGBoost no longer computes. */
enum {
  XGB_OUTPUT_VALUE = 0,
  XGB_OUTPUT_MARGIN = 1,
  XGB_OUTPUT_CONTRIBS = 2,
  XGB_OUTPUT_APPROX_CONTRIBS = 3,
  XGB_OUTPUT_INTERACTIONS = 4,
  XGB_OUTPUT_LEAF = 6
};

/* Predict against a DMatrix and copy the result into a caller-owned buffer.
 *
 * `output` is an XGB_OUTPUT_* number.  The prediction uses the rounds from
 * `iteration_begin` up to, not including, `iteration_end`; an end of 0 is the
 * number of boosted rounds.  A range without rounds is an error, except 0 to 0,
 * and so is one past the last round.  Only values and margins take a begin
 * other than 0, and a gblinear booster takes all its rounds only.  `training`
 * other than 0 drops trees of a dart booster, as in training, and starts a
 * model without rounds, which XGBoost refuses to predict with otherwise.
 *
 * `buffer_capacity` is the number of floats available in `out_buffer`; pass
 * 0 / NULL to size-probe.  `out_shape` has room for XGB_MAX_PREDICTION_DIM
 * numbers, of which the first `*out_dim` are the prediction's shape.
 *
 * Return values:
 *   0: success, prediction copied into out_buffer, shape written
 *   1: error — call xgb_last_error()
 *   2: out_buffer smaller than the shape; shape written, nothing copied.
 *      The caller may grow the buffer and retry.
 *
 * Predictions are copied immediately, so the booster-owned buffer used by
 * XGBoost internally (which is invalidated by the next predict call) does
 * not escape. */
int xgb_booster_predict(xgb_booster_t handle, int output,
                        uint64_t iteration_begin, uint64_t iteration_end,
                        xgb_dmatrix_t dmat, int training,
                        uint64_t buffer_capacity, float* out_buffer,
                        uint64_t* out_shape, uint64_t* out_dim);

/* Predict against a DMatrix again, from its base margin.
 *
 * A booster keeps its predictions for a DMatrix, for the next prediction,
 * evaluation or training round.  They include the base margin of their time.
 * Call this after a change of the margin, if the booster has used the DMatrix.
 * XGBoost keeps predictions by thread, and this is for the calling one. */
int xgb_booster_refresh_predictions(xgb_booster_t handle, xgb_dmatrix_t dmat);

/* CPU inplace prediction of values or margins, with the results of
 * `xgb_booster_predict`.  The inputs are read during the call only.
 *
 * Dense `values` are row-major, `nrow * ncol` floats.  CSR input is checked as
 * in `xgb_dmatrix_create_from_csr`.  `columns` is an array of `ncol`
 * pointers to `nrow` floats each.  A value equal to `missing`, or NaN, is
 * missing.
 *
 * `base_margin` is NULL, with `n_base_margin` 0, or row-major, with a multiple
 * of `nrow` floats: one per row and output of the model.
 *
 * Apple's arm64 packs an int on the stack, so ints are among the first eight
 * arguments. */
int xgb_booster_predict_from_dense(xgb_booster_t handle, int output,
                                   uint64_t iteration_begin,
                                   uint64_t iteration_end, const float* values,
                                   uint64_t nrow, uint64_t ncol, float missing,
                                   const float* base_margin,
                                   uint64_t n_base_margin,
                                   uint64_t buffer_capacity, float* out_buffer,
                                   uint64_t* out_shape, uint64_t* out_dim);
int xgb_booster_predict_from_csr(
    xgb_booster_t handle, int output, uint64_t iteration_begin,
    uint64_t iteration_end, const uint64_t* indptr, uint64_t n_indptr,
    const uint32_t* indices, const float* values, uint64_t nnz, uint64_t ncol,
    float missing, const float* base_margin, uint64_t n_base_margin,
    uint64_t buffer_capacity, float* out_buffer, uint64_t* out_shape,
    uint64_t* out_dim);
int xgb_booster_predict_from_columns(
    xgb_booster_t handle, int output, uint64_t iteration_begin,
    uint64_t iteration_end, const float* const* columns, uint64_t ncol,
    uint64_t nrow, float missing, const float* base_margin,
    uint64_t n_base_margin, uint64_t buffer_capacity, float* out_buffer,
    uint64_t* out_shape, uint64_t* out_dim);

/* Save the booster to a file.  XGBoost picks the format from the extension:
 * `.json` and `.ubj` are the supported portable formats. */
int xgb_booster_save_model(xgb_booster_t handle, const char* path);

/* Load a booster from a file written by `xgb_booster_save_model`. */
int xgb_booster_load_model(xgb_booster_t handle, const char* path);

/* Serialize the booster into a caller-owned byte buffer.
 *
 * `config` is a JSON string controlling the format, e.g. `{"format":"json"}`
 * or `{"format":"ubj"}` (the latter is the default UBJSON encoding).
 * Behaviour mirrors `xgb_booster_predict`:
 *   0: success, `*out_len` bytes written into `out_buffer`.
 *   1: error — call `xgb_last_error()`.
 *   2: buffer too small; `*out_len` holds the required size.  Resize and
 *      retry.  The booster-owned buffer is invalidated by the next save
 *      call, so we copy on every successful call. */
int xgb_booster_save_model_to_buffer(xgb_booster_t handle, const char* config,
                                     uint64_t buffer_capacity, char* out_buffer,
                                     uint64_t* out_len);

/* Load a booster from a byte buffer produced by save_model_to_buffer (or
 * an externally provided XGBoost JSON/UBJ blob). */
int xgb_booster_load_model_from_buffer(xgb_booster_t handle, const void* data,
                                       uint64_t len);

/* Memory snapshot serialization.  Unlike save_model_to_buffer, this captures
 * the full booster state (training caches, iteration counters, etc.) so a
 * snapshot taken mid-training can resume `update_one_iter` calls in a fresh
 * booster.  Same size-then-fill contract as save_model_to_buffer. */
int xgb_booster_serialize_to_buffer(xgb_booster_t handle,
                                    uint64_t buffer_capacity, char* out_buffer,
                                    uint64_t* out_len);

/* Restore a booster from a snapshot produced by serialize_to_buffer. */
int xgb_booster_unserialize_from_buffer(xgb_booster_t handle, const void* data,
                                        uint64_t len);

/* Save/load XGBoost's internal JSON config. */
int xgb_booster_save_json_config(xgb_booster_t handle, uint64_t buffer_capacity,
                                 char* out_buffer, uint64_t* out_len);
int xgb_booster_load_json_config(xgb_booster_t handle, const char* config);

/* Booster attributes.  `get` uses a size-then-fill contract and reports
 * `found=0` for missing attrs. */
int xgb_booster_set_attr(xgb_booster_t handle, const char* key,
                         const char* value);
int xgb_booster_delete_attr(xgb_booster_t handle, const char* key);
int xgb_booster_get_attr(xgb_booster_t handle, const char* key,
                         uint64_t buffer_capacity, char* out_buffer,
                         uint64_t* out_len, int* found);
int xgb_booster_get_attr_names(xgb_booster_t handle, uint64_t buffer_capacity,
                               char* out_buffer, uint64_t* out_len,
                               uint64_t* out_count);

/* Booster feature names/types. */
int xgb_booster_set_str_feature_info(xgb_booster_t handle, const char* field,
                                     const char** values, size_t len);
int xgb_booster_get_str_feature_info(xgb_booster_t handle, const char* field,
                                     uint64_t buffer_capacity, char* out_buffer,
                                     uint64_t* out_len, uint64_t* out_count);

/* Model dump APIs.  String arrays are copied into a NUL-separated buffer. */
int xgb_booster_dump_model(xgb_booster_t handle, const char* format,
                           int with_stats, uint64_t buffer_capacity,
                           char* out_buffer, uint64_t* out_len,
                           uint64_t* out_count);

int xgb_booster_dump_model_with_features(
    xgb_booster_t handle, const char** feature_names,
    const char** feature_types, size_t n_features, const char* format,
    int with_stats, uint64_t buffer_capacity, char* out_buffer,
    uint64_t* out_len, uint64_t* out_count);

/* Feature score / importance.  Features are copied as NUL-separated strings;
 * shape and scores are copied into caller-owned arrays. */
int xgb_booster_feature_score(xgb_booster_t handle, const char* config,
                              uint64_t feature_capacity, char* out_features,
                              uint64_t* out_feature_len,
                              uint64_t* out_n_features, uint64_t shape_capacity,
                              uint64_t* out_shape, uint64_t* out_dim,
                              uint64_t score_capacity, float* out_scores,
                              uint64_t* out_n_scores);

/* The kinds of split that xgb_booster_find_split_in_bin looks for. */
enum {
  XGB_SPLIT_NONE = 0,
  XGB_SPLIT_OF_NUMBERS = 1,
  XGB_SPLIT_OF_CATEGORIES = 2
};

/* Look for a split that sends the values of one bin of a quantile DMatrix two
 * ways.  The DMatrix has no more than the lower edge of the bin for them, so
 * XGBoost gives some of its rows a wrong score, without an error.
 *
 * That is a split of a feature of numbers at a value that is not an edge of its
 * bins, or by categories.  The trees are those of the rounds from
 * `iteration_begin` up to, not including, `iteration_end`; an end of 0 is the
 * number of boosted rounds.  `*out_kind` is an XGB_SPLIT_* number, and for a
 * split of numbers `*out_value` is where it is.
 *
 * This saves the model to memory and reads it. */
int xgb_booster_find_split_in_bin(xgb_booster_t handle,
                                  uint64_t iteration_begin,
                                  uint64_t iteration_end, xgb_dmatrix_t dmat,
                                  int* out_kind, uint64_t* out_feature,
                                  float* out_value);

/* Evaluate the booster on one or more DMatrices, returning the metric line
 * XGBoost would otherwise print after each round.  `names` are user-chosen
 * labels for each entry of `dmats` (e.g. "train", "test"); they appear in
 * the result string.
 *
 * Output is a UTF-8 byte string like:
 *   "[0]\ttrain-rmse:1.234\ttest-rmse:1.456"
 *
 * Same size-then-fill contract as predict / save_model_to_buffer:
 *   0: success, `*out_len` bytes (excluding any null terminator) written
 *      into `out_buffer`.
 *   1: error — call `xgb_last_error()`.
 *   2: out_buffer too small; `*out_len` holds the required size.  Resize
 *      and retry.  Booster-owned buffer never escapes. */
int xgb_booster_eval_one_iter(xgb_booster_t handle, int iter,
                              const xgb_dmatrix_t* dmats, const char** names,
                              size_t n_dmats, uint64_t buffer_capacity,
                              char* out_buffer, uint64_t* out_len);

#ifdef __cplusplus
}
#endif
