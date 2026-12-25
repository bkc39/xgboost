#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/xgbcompat.hpp"

namespace xgbcompat_test_support {

inline std::string array_interface(std::uintptr_t ptr,
                                   const std::string& typestr,
                                   std::initializer_list<std::uint64_t> shape) {
  std::ostringstream os;
  os << "{\"data\":[" << ptr << ",false],\"typestr\":\"" << typestr
     << "\",\"shape\":[";
  bool first = true;
  for (std::uint64_t dim : shape) {
    if (!first)
      os << ",";
    first = false;
    os << dim;
  }
  os << "],\"version\":3}";
  return os.str();
}

// CSR or CSC input; `bound` is the ncol or nrow that goes with it.
struct SparseInput {
  std::vector<std::uint64_t> indptr;
  std::vector<std::uint32_t> indices;
  std::vector<float> data;
  std::uint64_t bound;
};

struct BadSparseInput {
  SparseInput input;
  std::string error;
};

// Input that XGBoost reads or writes out of bounds, or never finishes.
inline std::vector<BadSparseInput> bad_sparse_inputs(
    const std::string& bound_name) {
  return {
      {{{0, 100000000, 2}, {0, 1}, {1.0f, 2.0f}, 3},
       "indptr[2] is 2, but indptr[1] is 100000000"},
      {{{0, 2, 1, 2}, {0, 1}, {1.0f, 2.0f}, 3},
       "indptr[2] is 1, but indptr[1] is 2"},
      {{{1, 2}, {0, 1}, {1.0f, 2.0f}, 3}, "indptr[0] is 1, not 0"},
      {{{0, 1, 3}, {0, 1}, {1.0f, 2.0f}, 3},
       "indptr[2] is 3, but data has length 2"},
      {{{0, 1}, {0, 1}, {1.0f, 2.0f}, 3},
       "indptr[1] is 1, but data has length 2"},
      {{{}, {}, {}, 3}, "indptr is empty"},
      {{{0, 2}, {0, 3}, {1.0f, 2.0f}, 3},
       "indices[1] is 3, but " + bound_name + " is 3"},
      {{{0, 2}, {4294967295u, 0}, {1.0f, 2.0f}, 3},
       "indices[0] is 4294967295, but " + bound_name + " is 3"},
  };
}

// A small known-fittable regression target.
struct RegressionFixture {
  std::vector<float> features;
  std::vector<float> labels;
  std::uint64_t nrow;
  std::uint64_t ncol;
};

// XGBoost requires `type` in the predict config; "{}" triggers a fatal
// "Argument `type` is required".  This is the standard inference config.
constexpr const char* kPredictConfig =
    "{\"type\":0,\"training\":false,"
    "\"iteration_begin\":0,\"iteration_end\":0,"
    "\"strict_shape\":false}";

constexpr const char* kInplacePredictConfig =
    "{\"type\":0,\"training\":false,"
    "\"iteration_begin\":0,\"iteration_end\":0,"
    "\"strict_shape\":false,\"missing\":-1.0}";

inline RegressionFixture make_regression_fixture() {
  return {
      /*features=*/{
          1.0f, 2.0f, 0.5f, 2.0f, 1.0f, 1.5f, 3.0f, 0.5f,
          0.0f, 0.5f, 3.0f, 2.0f, 4.0f, 2.0f, 1.0f, 1.5f,
          1.5f, 0.5f, 2.5f, 3.5f, 1.5f, 0.0f, 1.0f, 0.0f,
      },
      /*labels=*/{3.5f, 3.5f, 6.5f, 2.0f, 9.0f, 4.0f, 7.0f, 1.0f},
      /*nrow=*/8,
      /*ncol=*/3,
  };
}

inline xgb_dmatrix_t make_train_matrix(const RegressionFixture& f) {
  xgb_dmatrix_t dtrain =
      xgb_dmatrix_create_from_mat(f.features.data(), f.nrow, f.ncol, -1.0f);
  if (dtrain) {
    xgb_dmatrix_set_float_info(dtrain, "label", f.labels.data(),
                               f.labels.size());
  }
  return dtrain;
}

struct Prediction {
  int rc;
  std::vector<float> values;
  std::vector<std::uint64_t> shape;
};

// `predict` takes the last four arguments of the predict functions.
template <typename Predict>
Prediction predicted(std::uint64_t capacity, const Predict& predict) {
  std::vector<float> values(capacity, -42.0f);
  std::uint64_t shape[XGB_MAX_PREDICTION_DIM] = {};
  std::uint64_t dim = 99;
  const int rc = predict(capacity, values.data(), &shape[0], &dim);
  EXPECT_LE(dim, XGB_MAX_PREDICTION_DIM);
  Prediction out{rc, std::move(values), {}};
  out.shape.assign(shape, shape + dim);
  if (rc == 0) {
    out.values.resize(std::accumulate(out.shape.begin(), out.shape.end(),
                                      std::uint64_t{1}, std::multiplies<>()));
  }
  return out;
}

inline std::vector<float> predict_with_dmatrix(xgb_booster_t booster,
                                               xgb_dmatrix_t dmat,
                                               std::size_t nrow) {
  return predicted(nrow,
                   [&](auto... out) {
                     return xgb_booster_predict(booster, dmat, kPredictConfig,
                                                out...);
                   })
      .values;
}

// Train a small regressor for serialization and inspection tests.  Returns
// owned handles; callers must free both.
struct TrainedModel {
  xgb_booster_t booster;
  xgb_dmatrix_t dtrain;
  std::vector<float> baseline_predictions;
};

inline TrainedModel train_small_regressor(int rounds) {
  TrainedModel out{};
  const auto f = make_regression_fixture();
  out.dtrain = make_train_matrix(f);
  if (!out.dtrain)
    return out;
  const xgb_dmatrix_t cache[] = {out.dtrain};
  out.booster = xgb_booster_create(cache, 1);
  if (!out.booster)
    return out;
  xgb_booster_set_param(out.booster, "objective", "reg:squarederror");
  xgb_booster_set_param(out.booster, "max_depth", "3");
  xgb_booster_set_param(out.booster, "eta", "0.1");
  xgb_booster_set_param(out.booster, "verbosity", "0");
  for (int i = 0; i < rounds; ++i) {
    xgb_booster_update_one_iter(out.booster, i, out.dtrain);
  }
  out.baseline_predictions =
      predict_with_dmatrix(out.booster, out.dtrain, f.nrow);
  return out;
}

inline std::string make_temp_path(const char* suffix) {
  return ::testing::TempDir() + "xgbcompat_model_" +
         std::to_string(::testing::UnitTest::GetInstance()->random_seed()) +
         suffix;
}

}  // namespace xgbcompat_test_support
