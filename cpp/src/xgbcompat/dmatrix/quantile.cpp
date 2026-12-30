#include <xgboost/c_api.h>

#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/detail/array_interface.hpp"
#include "xgbcompat/detail/batch_source.hpp"
#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/detail/handles.hpp"
#include "xgbcompat/detail/sparse.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using xgbcompat::check;
using xgbcompat::refuse;
using xgbcompat::detail::as_dmatrix;

// All of the data in one batch, which `Set` gives to a proxy.
template <typename Set>
class OneBatch final : public xgbcompat::BatchSource {
 public:
  explicit OneBatch(Set set) : set_(std::move(set)) {}
  void reset() override {
    given_ = false;
  }
  bool next(DMatrixHandle proxy) override {
    if (given_) {
      return false;
    }
    set_(proxy);
    given_ = true;
    return true;
  }

 private:
  Set set_;
  bool given_ = false;
};

std::vector<float> float_info(DMatrixHandle matrix, const char* field) {
  bst_ulong length = 0;
  const float* values = nullptr;
  check(XGDMatrixGetFloatInfo(matrix, field, &length, &values),
        "XGDMatrixGetFloatInfo");
  return length == 0 ? std::vector<float>()
                     : std::vector<float>(values, values + length);
}

std::vector<std::uint32_t> group_offsets(DMatrixHandle matrix) {
  bst_ulong length = 0;
  const unsigned* values = nullptr;
  check(XGDMatrixGetUIntInfo(matrix, "group_ptr", &length, &values),
        "XGDMatrixGetUIntInfo");
  return length == 0 ? std::vector<std::uint32_t>()
                     : std::vector<std::uint32_t>(values, values + length);
}

[[noreturn]] void refuse_length(const char* field, std::uint64_t length,
                                const std::string& expected) {
  refuse(std::string(field) + " has length " + std::to_string(length) +
         ", but there are " + expected);
}

// XGBoost checks these lengths when it trains, after it has used the weights
// and the groups for the bins.
void check_lengths(DMatrixHandle proxy, std::uint64_t nrow,
                   std::uint64_t ncol) {
  const std::string rows = std::to_string(nrow) + " rows";
  const auto groups = group_offsets(proxy);
  if (!groups.empty() && groups.back() != nrow) {
    refuse("the groups have " + std::to_string(groups.back()) +
           " rows, but there are " + rows);
  }
  const auto expect = [&](const char* field, std::uint64_t count,
                          const std::string& expected) {
    const std::uint64_t length = float_info(proxy, field).size();
    if (length != 0 && length != count) {
      refuse_length(field, length, expected);
    }
  };
  if (groups.empty()) {
    expect("weight", nrow, rows);
  } else {
    expect("weight", groups.size() - 1,
           std::to_string(groups.size() - 1) + " groups");
  }
  expect("label_lower_bound", nrow, rows);
  expect("label_upper_bound", nrow, rows);
  expect("feature_weights", ncol, std::to_string(ncol) + " columns");
}

// XGBoost makes rows of labels and margins as they are set, which it cannot do
// before the proxy has rows.
void shape_rows(DMatrixHandle proxy, const char* field, std::uint64_t nrow) {
  const auto values = float_info(proxy, field);
  if (values.empty() || values.size() == nrow) {
    return;
  }
  if (nrow == 0 || values.size() % nrow != 0) {
    refuse_length(field, values.size(), std::to_string(nrow) + " rows");
  }
  check(XGDMatrixSetFloatInfo(proxy, field, values.data(), values.size()),
        "XGDMatrixSetFloatInfo");
}

void check_columns(std::uint64_t ncol) {
  if (ncol == 0) {
    refuse("there are no columns");
  }
  if (ncol > std::numeric_limits<std::uint32_t>::max()) {
    refuse("ncol is " + std::to_string(ncol) + ", but at most 4294967295");
  }
}

template <typename Set>
xgb_dmatrix_t create(xgb_dmatrix_t proxy, xgb_dmatrix_t ref, std::uint64_t nrow,
                     std::uint64_t ncol, const char* config, Set set) {
  DMatrixHandle const target = as_dmatrix(proxy);
  set(target);
  check_lengths(target, nrow, ncol);
  shape_rows(target, "label", nrow);
  shape_rows(target, "base_margin", nrow);
  OneBatch<Set> source(std::move(set));
  return xgbcompat::create_quantile_dmatrix(source, target, as_dmatrix(ref),
                                            config);
}

xgb_dmatrix_t create_from_csr(xgb_dmatrix_t proxy, xgb_dmatrix_t ref,
                              const xgbcompat::SparseInterfaces& arrays,
                              std::uint64_t nrow, std::uint64_t ncol,
                              const char* config) {
  return create(proxy, ref, nrow, ncol, config, [&](DMatrixHandle target) {
    check(XGProxyDMatrixSetDataCSR(
              target, arrays.indptr.c_str(), arrays.indices.c_str(),
              arrays.values.c_str(), static_cast<bst_ulong>(ncol)),
          "XGProxyDMatrixSetDataCSR");
  });
}

template <typename Make>
xgb_dmatrix_t made(const char* who, const Make& make) {
  try {
    return make();
  } catch (const std::bad_alloc&) {
    xgbcompat::g_last_error = std::string(who) + ": out of memory";
  } catch (const std::length_error&) {
    xgbcompat::g_last_error = std::string(who) + ": out of memory";
  } catch (const std::exception&) {
    // check and refuse have set the message.
  } catch (...) {
    xgbcompat::g_last_error = std::string(who) + ": unknown exception";
  }
  return nullptr;
}

template <typename Make>
xgb_dmatrix_t made_from(const char* who, xgb_dmatrix_t proxy,
                        const char* config, const Make& make) {
  return made(who, [&] {
    if (!proxy) {
      refuse("proxy is null");
    }
    if (!config) {
      refuse("config is null");
    }
    return make();
  });
}

}  // namespace

extern "C" {

xgb_dmatrix_t xgb_proxy_dmatrix_create(void) {
  return made("xgb_proxy_dmatrix_create", [] {
    DMatrixHandle proxy = nullptr;
    check(XGProxyDMatrixCreate(&proxy), "XGProxyDMatrixCreate");
    return static_cast<xgb_dmatrix_t>(proxy);
  });
}

xgb_dmatrix_t xgb_quantile_dmatrix_create_from_dense(
    xgb_dmatrix_t proxy, xgb_dmatrix_t ref, const float* values, uint64_t nrow,
    uint64_t ncol, const char* config) {
  return made_from(
      "xgb_quantile_dmatrix_create_from_dense", proxy, config, [&] {
        check_columns(ncol);
        const std::string array =
            xgbcompat::array_interface("values", values, {nrow, ncol});
        return create(proxy, ref, nrow, ncol, config,
                      [&](DMatrixHandle target) {
                        check(XGProxyDMatrixSetDataDense(target, array.c_str()),
                              "XGProxyDMatrixSetDataDense");
                      });
      });
}

xgb_dmatrix_t xgb_quantile_dmatrix_create_from_csr(
    xgb_dmatrix_t proxy, xgb_dmatrix_t ref, const uint64_t* indptr,
    uint64_t n_indptr, const uint32_t* indices, const float* values,
    uint64_t nnz, uint64_t ncol, const char* config) {
  return made_from("xgb_quantile_dmatrix_create_from_csr", proxy, config, [&] {
    check_columns(ncol);
    const xgbcompat::SparseArrays input{indptr, n_indptr, indices, values, nnz};
    const auto arrays = xgbcompat::checked_interfaces(input, "ncol", ncol);
    if (xgbcompat::rows_in_order(input)) {
      return create_from_csr(proxy, ref, arrays, n_indptr - 1, ncol, config);
    }
    const auto sorted = xgbcompat::with_rows_in_order(input);
    return create_from_csr(
        proxy, ref,
        xgbcompat::checked_interfaces(sorted.arrays(), "ncol", ncol),
        n_indptr - 1, ncol, config);
  });
}

xgb_dmatrix_t xgb_quantile_dmatrix_create_from_csc(
    xgb_dmatrix_t proxy, xgb_dmatrix_t ref, const uint64_t* indptr,
    uint64_t n_indptr, const uint32_t* indices, const float* values,
    uint64_t nnz, uint64_t nrow, const char* config) {
  return made_from("xgb_quantile_dmatrix_create_from_csc", proxy, config, [&] {
    if (nrow == xgbcompat::kInferBound) {
      refuse("nrow is " + std::to_string(nrow));
    }
    const xgbcompat::SparseArrays input{indptr, n_indptr, indices, values, nnz};
    xgbcompat::checked_interfaces(input, "nrow", nrow);
    const std::uint64_t ncol = n_indptr - 1;
    check_columns(ncol);
    const auto rows = xgbcompat::csc_to_csr(input, nrow);
    xgbcompat::rows_in_order(rows.arrays());
    return create_from_csr(
        proxy, ref, xgbcompat::checked_interfaces(rows.arrays(), "ncol", ncol),
        nrow, ncol, config);
  });
}

xgb_dmatrix_t xgb_quantile_dmatrix_create_from_columns(
    xgb_dmatrix_t proxy, xgb_dmatrix_t ref, const float* const* columns,
    uint64_t ncol, uint64_t nrow, const char* config) {
  return made_from(
      "xgb_quantile_dmatrix_create_from_columns", proxy, config, [&] {
        const std::string arrays =
            xgbcompat::column_interfaces(columns, ncol, nrow);
        return create(
            proxy, ref, nrow, ncol, config, [&](DMatrixHandle target) {
              check(XGProxyDMatrixSetDataColumnar(target, arrays.c_str()),
                    "XGProxyDMatrixSetDataColumnar");
            });
      });
}

}  // extern "C"
