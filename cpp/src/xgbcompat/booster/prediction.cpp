#include <xgboost/c_api.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string>

#include "xgbcompat/detail/array_interface.hpp"
#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/detail/handles.hpp"
#include "xgbcompat/detail/sparse.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

struct Output {
  std::uint64_t capacity;
  float* buffer;
  std::uint64_t* shape;
  std::uint64_t* dim;
};

struct Prediction {
  const bst_ulong* shape = nullptr;
  bst_ulong dim = 0;
  const float* values = nullptr;
};

int copy_prediction(const Prediction& from, const Output& to) {
  if (from.dim > XGB_MAX_PREDICTION_DIM) {
    xgbcompat::g_last_error =
        "a prediction has " + std::to_string(from.dim) + " dimensions";
    return 1;
  }
  std::uint64_t total = 1;
  for (bst_ulong i = 0; i < from.dim; ++i) {
    const std::uint64_t dimension = from.shape[i];
    if (dimension != 0 &&
        total > std::numeric_limits<std::uint64_t>::max() / dimension) {
      xgbcompat::g_last_error = "the size of a prediction overflows";
      return 1;
    }
    total *= dimension;
  }
  if (total > 0 && !from.values) {
    xgbcompat::g_last_error = "a prediction has no values";
    return 1;
  }
  std::copy_n(from.shape, from.dim, to.shape);
  *to.dim = from.dim;
  if (to.capacity < total) {
    return 2;
  }
  std::copy_n(from.values, total, to.buffer);
  return 0;
}

int invalid(const char* where) {
  xgbcompat::g_last_error = std::string(where) + ": invalid argument";
  return 1;
}

template <typename Predict>
int predict_into(const char* where, const Output& out, const Predict& predict) {
  if (!out.shape || !out.dim || (out.capacity > 0 && !out.buffer)) {
    return invalid(where);
  }
  *out.dim = 0;
  try {
    Prediction prediction;
    predict(prediction);
    return copy_prediction(prediction, out);
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    xgbcompat::g_last_error = std::string(where) + ": unknown exception";
    return 1;
  }
}

struct FreeDMatrix {
  void operator()(void* handle) const {
    XGDMatrixFree(handle);
  }
};
using OwnedDMatrix = std::unique_ptr<void, FreeDMatrix>;

// XGBoost takes the base margin of an inplace prediction from a proxy DMatrix,
// which is NULL without one.
OwnedDMatrix margin_proxy(const float* base_margin, std::uint64_t length,
                          std::uint64_t nrow) {
  if (!base_margin && length == 0) {
    return nullptr;
  }
  const bool divides =
      nrow == 0 ? length == 0 : length > 0 && length % nrow == 0;
  if (!divides) {
    xgbcompat::refuse("base_margin has length " + std::to_string(length) +
                      ", but there are " + std::to_string(nrow) + " rows");
  }
  if (nrow == 0) {
    return nullptr;
  }
  const std::string margin = xgbcompat::array_interface(
      "base_margin", base_margin, {nrow, length / nrow});
  DMatrixHandle handle = nullptr;
  xgbcompat::check(XGProxyDMatrixCreate(&handle), "XGProxyDMatrixCreate");
  OwnedDMatrix proxy(handle);
  xgbcompat::check(
      XGDMatrixSetInfoFromInterface(handle, "base_margin", margin.c_str()),
      "XGDMatrixSetInfoFromInterface");
  return proxy;
}

}  // namespace

extern "C" {

int xgb_booster_predict(xgb_booster_t handle, xgb_dmatrix_t dmat,
                        const char* config, uint64_t buffer_capacity,
                        float* out_buffer, uint64_t* out_shape,
                        uint64_t* out_dim) {
  if (!handle || !dmat || !config) {
    return invalid("xgb_booster_predict");
  }
  return predict_into(
      "xgb_booster_predict", {buffer_capacity, out_buffer, out_shape, out_dim},
      [&](Prediction& out) {
        xgbcompat::check(XGBoosterPredictFromDMatrix(
                             static_cast<BoosterHandle>(handle),
                             static_cast<DMatrixHandle>(dmat), config,
                             &out.shape, &out.dim, &out.values),
                         "XGBoosterPredictFromDMatrix");
      });
}

int xgb_booster_predict_from_dense(xgb_booster_t handle, const float* values,
                                   uint64_t nrow, uint64_t ncol,
                                   const float* base_margin,
                                   uint64_t n_base_margin, const char* config,
                                   uint64_t buffer_capacity, float* out_buffer,
                                   uint64_t* out_shape, uint64_t* out_dim) {
  if (!handle || !config) {
    return invalid("xgb_booster_predict_from_dense");
  }
  return predict_into(
      "xgb_booster_predict_from_dense",
      {buffer_capacity, out_buffer, out_shape, out_dim}, [&](Prediction& out) {
        const std::string array =
            xgbcompat::array_interface("values", values, {nrow, ncol});
        const auto proxy = margin_proxy(base_margin, n_base_margin, nrow);
        xgbcompat::check(
            XGBoosterPredictFromDense(static_cast<BoosterHandle>(handle),
                                      array.c_str(), config, proxy.get(),
                                      &out.shape, &out.dim, &out.values),
            "XGBoosterPredictFromDense");
      });
}

int xgb_booster_predict_from_csr(xgb_booster_t handle, const uint64_t* indptr,
                                 uint64_t n_indptr, const uint32_t* indices,
                                 const float* values, uint64_t nnz,
                                 uint64_t ncol, const float* base_margin,
                                 uint64_t n_base_margin, const char* config,
                                 uint64_t buffer_capacity, float* out_buffer,
                                 uint64_t* out_shape, uint64_t* out_dim) {
  if (!handle || !config) {
    return invalid("xgb_booster_predict_from_csr");
  }
  return predict_into(
      "xgb_booster_predict_from_csr",
      {buffer_capacity, out_buffer, out_shape, out_dim}, [&](Prediction& out) {
        // XGBoost narrows ncol to 32 bits before it compares it with the
        // model's.
        const auto arrays = xgbcompat::checked_interfaces(
            {indptr, n_indptr, indices, values, nnz}, "ncol",
            static_cast<uint32_t>(ncol));
        const auto proxy =
            margin_proxy(base_margin, n_base_margin, n_indptr - 1);
        xgbcompat::check(
            XGBoosterPredictFromCSR(
                static_cast<BoosterHandle>(handle), arrays.indptr.c_str(),
                arrays.indices.c_str(), arrays.values.c_str(),
                static_cast<bst_ulong>(ncol), config, proxy.get(), &out.shape,
                &out.dim, &out.values),
            "XGBoosterPredictFromCSR");
      });
}

int xgb_booster_predict_from_columnar(xgb_booster_t handle, const char* values,
                                      uint64_t nrow, const float* base_margin,
                                      uint64_t n_base_margin,
                                      const char* config,
                                      uint64_t buffer_capacity,
                                      float* out_buffer, uint64_t* out_shape,
                                      uint64_t* out_dim) {
  if (!handle || !values || !config) {
    return invalid("xgb_booster_predict_from_columnar");
  }
  return predict_into(
      "xgb_booster_predict_from_columnar",
      {buffer_capacity, out_buffer, out_shape, out_dim}, [&](Prediction& out) {
        const auto proxy = margin_proxy(base_margin, n_base_margin, nrow);
        xgbcompat::check(XGBoosterPredictFromColumnar(
                             static_cast<BoosterHandle>(handle), values, config,
                             proxy.get(), &out.shape, &out.dim, &out.values),
                         "XGBoosterPredictFromColumnar");
      });
}

}  // extern "C"
