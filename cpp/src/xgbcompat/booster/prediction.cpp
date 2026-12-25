#include <xgboost/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>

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

// Rounds `begin` up to `end`, where an end of 0 is the last round.
struct Rounds {
  std::uint64_t begin;
  std::uint64_t end;
};

struct BaseMargin {
  const float* values;
  std::uint64_t length;
};

// XGBoost escapes the quotes in a string of its config, so only the parameter
// itself matches.
bool is_booster(BoosterHandle booster, const std::string& name) {
  bst_ulong length = 0;
  const char* config = nullptr;
  xgbcompat::check(XGBoosterSaveJsonConfig(booster, &length, &config),
                   "XGBoosterSaveJsonConfig");
  return std::string_view(config, length)
             .find("\"booster\":\"" + name + "\"") != std::string_view::npos;
}

// Returns the number of boosted rounds.  XGBoost follows a range past them out
// of bounds, returns whatever its buffer holds for an empty one, and ignores
// the bounds that a gblinear booster or an output does not support.
std::uint64_t check_rounds(BoosterHandle booster, int output, Rounds range) {
  int boosted = 0;
  xgbcompat::check(XGBoosterBoostedRounds(booster, &boosted),
                   "XGBoosterBoostedRounds");
  const auto rounds = static_cast<std::uint64_t>(boosted);
  if (range.begin == 0 && range.end == 0) {
    return rounds;
  }
  const std::string given = "iteration range (" + std::to_string(range.begin) +
                            ", " + std::to_string(range.end) + ")";
  const std::uint64_t end = range.end == 0 ? rounds : range.end;
  if (range.begin >= end || end > rounds) {
    xgbcompat::refuse(given + " is empty or past the last of " +
                      std::to_string(rounds) + " boosted rounds");
  }
  if (range.begin != 0 && output > XGB_OUTPUT_MARGIN) {
    xgbcompat::refuse(given +
                      " does not begin at 0, as contributions, interactions "
                      "and leaves require; slice the booster instead");
  }
  if (end - range.begin < rounds && is_booster(booster, "gblinear")) {
    xgbcompat::refuse(given + " leaves out some of the " +
                      std::to_string(rounds) +
                      " rounds, which a gblinear booster cannot");
  }
  return rounds;
}

std::string predict_config(int output, Rounds range, bool training) {
  return "\"type\":" + std::to_string(output) +
         ",\"iteration_begin\":" + std::to_string(range.begin) +
         ",\"iteration_end\":" + std::to_string(range.end) +
         ",\"training\":" + (training ? "true" : "false") +
         ",\"strict_shape\":false";
}

std::string json_number(float value) {
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value < 0 ? "-Infinity" : "Infinity";
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out.precision(std::numeric_limits<float>::max_digits10);
  out << value;
  return out.str();
}

std::string dmatrix_config(BoosterHandle booster, int output, Rounds range,
                           bool training) {
  if (output < XGB_OUTPUT_VALUE || output > XGB_OUTPUT_LEAF) {
    xgbcompat::refuse("there is no output " + std::to_string(output));
  }
  check_rounds(booster, output, range);
  return "{" + predict_config(output, range, training) + "}";
}

std::string inplace_config(BoosterHandle booster, int output, Rounds range,
                           float missing) {
  if (output != XGB_OUTPUT_VALUE && output != XGB_OUTPUT_MARGIN) {
    xgbcompat::refuse("output " + std::to_string(output) +
                      " needs a DMatrix; only values and margins are "
                      "predicted in place");
  }
  if (check_rounds(booster, output, range) == 0 &&
      is_booster(booster, "dart")) {
    xgbcompat::refuse(
        "a dart booster without rounds cannot predict in place; predict from "
        "a DMatrix");
  }
  return "{" + predict_config(output, range, false) +
         ",\"missing\":" + json_number(missing) + "}";
}

struct FreeDMatrix {
  void operator()(void* handle) const {
    XGDMatrixFree(handle);
  }
};
using OwnedDMatrix = std::unique_ptr<void, FreeDMatrix>;

// XGBoost takes the base margin of an inplace prediction from a proxy DMatrix,
// which is NULL without one.  Of dart, it adds the margin once per tree.
OwnedDMatrix margin_proxy(BoosterHandle booster, BaseMargin base_margin,
                          std::uint64_t nrow) {
  const auto [values, length] = base_margin;
  if (!values && length == 0) {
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
  if (is_booster(booster, "dart")) {
    xgbcompat::refuse(
        "a dart booster cannot predict in place with a base_margin; set it on "
        "a DMatrix and predict from that");
  }
  const std::string margin =
      xgbcompat::array_interface("base_margin", values, {nrow, length / nrow});
  DMatrixHandle handle = nullptr;
  xgbcompat::check(XGProxyDMatrixCreate(&handle), "XGProxyDMatrixCreate");
  OwnedDMatrix proxy(handle);
  xgbcompat::check(
      XGDMatrixSetInfoFromInterface(handle, "base_margin", margin.c_str()),
      "XGDMatrixSetInfoFromInterface");
  return proxy;
}

void predict_margin(BoosterHandle booster, DMatrixHandle dmat, Rounds range) {
  const std::string config =
      "{" + predict_config(XGB_OUTPUT_MARGIN, range, false) + "}";
  Prediction out;
  xgbcompat::check(
      XGBoosterPredictFromDMatrix(booster, dmat, config.c_str(), &out.shape,
                                  &out.dim, &out.values),
      "XGBoosterPredictFromDMatrix");
}

}  // namespace

extern "C" {

int xgb_booster_refresh_predictions(xgb_booster_t handle, xgb_dmatrix_t dmat) {
  const char* const where = "xgb_booster_refresh_predictions";
  if (!handle || !dmat) {
    return invalid(where);
  }
  auto* const booster = static_cast<BoosterHandle>(handle);
  try {
    const std::uint64_t rounds = check_rounds(booster, XGB_OUTPUT_MARGIN, {});
    // It keeps no predictions, and refuses a range that does not begin at 0.
    if (is_booster(booster, "gblinear")) {
      return 0;
    }
    // The rounds after the last are none, and XGBoost keeps nothing for a range
    // that does not begin at 0.  The second prediction starts from the margin.
    if (rounds > 0) {
      predict_margin(booster, dmat, {rounds, 0});
    }
    predict_margin(booster, dmat, {0, 0});
    return 0;
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    xgbcompat::g_last_error = std::string(where) + ": unknown exception";
    return 1;
  }
}

int xgb_booster_predict(xgb_booster_t handle, int output,
                        uint64_t iteration_begin, uint64_t iteration_end,
                        xgb_dmatrix_t dmat, int training,
                        uint64_t buffer_capacity, float* out_buffer,
                        uint64_t* out_shape, uint64_t* out_dim) {
  const char* const where = "xgb_booster_predict";
  if (!handle || !dmat) {
    return invalid(where);
  }
  return predict_into(
      where, {buffer_capacity, out_buffer, out_shape, out_dim},
      [&, booster = static_cast<BoosterHandle>(handle)](Prediction& out) {
        const std::string config = dmatrix_config(
            booster, output, {iteration_begin, iteration_end}, training != 0);
        xgbcompat::check(XGBoosterPredictFromDMatrix(
                             booster, static_cast<DMatrixHandle>(dmat),
                             config.c_str(), &out.shape, &out.dim, &out.values),
                         "XGBoosterPredictFromDMatrix");
      });
}

int xgb_booster_predict_from_dense(xgb_booster_t handle, int output,
                                   uint64_t iteration_begin,
                                   uint64_t iteration_end, const float* values,
                                   uint64_t nrow, uint64_t ncol, float missing,
                                   const float* base_margin,
                                   uint64_t n_base_margin,
                                   uint64_t buffer_capacity, float* out_buffer,
                                   uint64_t* out_shape, uint64_t* out_dim) {
  const char* const where = "xgb_booster_predict_from_dense";
  if (!handle) {
    return invalid(where);
  }
  return predict_into(
      where, {buffer_capacity, out_buffer, out_shape, out_dim},
      [&, booster = static_cast<BoosterHandle>(handle)](Prediction& out) {
        const std::string array =
            xgbcompat::array_interface("values", values, {nrow, ncol});
        const std::string config = inplace_config(
            booster, output, {iteration_begin, iteration_end}, missing);
        const auto proxy =
            margin_proxy(booster, {base_margin, n_base_margin}, nrow);
        xgbcompat::check(XGBoosterPredictFromDense(
                             booster, array.c_str(), config.c_str(),
                             proxy.get(), &out.shape, &out.dim, &out.values),
                         "XGBoosterPredictFromDense");
      });
}

int xgb_booster_predict_from_csr(
    xgb_booster_t handle, int output, uint64_t iteration_begin,
    uint64_t iteration_end, const uint64_t* indptr, uint64_t n_indptr,
    const uint32_t* indices, const float* values, uint64_t nnz, uint64_t ncol,
    float missing, const float* base_margin, uint64_t n_base_margin,
    uint64_t buffer_capacity, float* out_buffer, uint64_t* out_shape,
    uint64_t* out_dim) {
  const char* const where = "xgb_booster_predict_from_csr";
  if (!handle) {
    return invalid(where);
  }
  return predict_into(
      where, {buffer_capacity, out_buffer, out_shape, out_dim},
      [&, booster = static_cast<BoosterHandle>(handle)](Prediction& out) {
        // XGBoost narrows ncol to 32 bits before it compares it with the
        // model's.
        const auto arrays = xgbcompat::checked_interfaces(
            {indptr, n_indptr, indices, values, nnz}, "ncol",
            static_cast<uint32_t>(ncol));
        const std::string config = inplace_config(
            booster, output, {iteration_begin, iteration_end}, missing);
        const auto proxy =
            margin_proxy(booster, {base_margin, n_base_margin}, n_indptr - 1);
        xgbcompat::check(
            XGBoosterPredictFromCSR(
                booster, arrays.indptr.c_str(), arrays.indices.c_str(),
                arrays.values.c_str(), static_cast<bst_ulong>(ncol),
                config.c_str(), proxy.get(), &out.shape, &out.dim, &out.values),
            "XGBoosterPredictFromCSR");
      });
}

int xgb_booster_predict_from_columnar(
    xgb_booster_t handle, int output, uint64_t iteration_begin,
    uint64_t iteration_end, const char* values, uint64_t nrow, float missing,
    const float* base_margin, uint64_t n_base_margin, uint64_t buffer_capacity,
    float* out_buffer, uint64_t* out_shape, uint64_t* out_dim) {
  const char* const where = "xgb_booster_predict_from_columnar";
  if (!handle || !values) {
    return invalid(where);
  }
  return predict_into(
      where, {buffer_capacity, out_buffer, out_shape, out_dim},
      [&, booster = static_cast<BoosterHandle>(handle)](Prediction& out) {
        const std::string config = inplace_config(
            booster, output, {iteration_begin, iteration_end}, missing);
        const auto proxy =
            margin_proxy(booster, {base_margin, n_base_margin}, nrow);
        xgbcompat::check(XGBoosterPredictFromColumnar(
                             booster, values, config.c_str(), proxy.get(),
                             &out.shape, &out.dim, &out.values),
                         "XGBoosterPredictFromColumnar");
      });
}

}  // extern "C"
