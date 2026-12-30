#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace xgbcompat_test_support {

struct Columns {
  std::vector<std::vector<float>> values;
  std::vector<const float*> addresses;

  explicit Columns(const RegressionFixture& f) {
    values.resize(f.ncol);
    for (std::size_t c = 0; c < f.ncol; ++c) {
      for (std::size_t r = 0; r < f.nrow; ++r) {
        values[c].push_back(f.features[r * f.ncol + c]);
      }
      addresses.push_back(values[c].data());
    }
  }
};

inline SparseInput all_values(const RegressionFixture& f) {
  SparseInput csr{{}, {}, f.features, f.ncol};
  for (std::size_t r = 0; r <= f.nrow; ++r) {
    csr.indptr.push_back(r * f.ncol);
  }
  for (std::size_t i = 0; i < f.features.size(); ++i) {
    csr.indices.push_back(static_cast<std::uint32_t>(i % f.ncol));
  }
  return csr;
}

// What the in-place functions take beside the data.
struct Request {
  int output = XGB_OUTPUT_VALUE;
  Range range = {};
  const float* margin = nullptr;
  std::uint64_t n_margin = 0;
  float missing = -1.0f;
  std::uint64_t capacity = 1000;

  Request with_margin(const std::vector<float>& values) const {
    Request request = *this;
    request.margin = values.data();
    request.n_margin = values.size();
    return request;
  }
};

inline Prediction predict_dense(const Model& m, const Request& r) {
  const auto& f = m.fixture;
  return predicted(r.capacity, [&](auto... out) {
    return xgb_booster_predict_from_dense(
        m.booster, r.output, r.range.begin, r.range.end, f.features.data(),
        f.nrow, f.ncol, r.missing, r.margin, r.n_margin, out...);
  });
}

inline Prediction predict_csr(const Model& m, const SparseInput& in,
                              const Request& r) {
  return predicted(r.capacity, [&](auto... out) {
    return xgb_booster_predict_from_csr(
        m.booster, r.output, r.range.begin, r.range.end, in.indptr.data(),
        in.indptr.size(), in.indices.data(), in.data.data(), in.data.size(),
        in.bound, r.missing, r.margin, r.n_margin, out...);
  });
}

inline Prediction predict_columns(const Model& m,
                                  const std::vector<const float*>& columns,
                                  std::uint64_t nrow, const Request& r) {
  return predicted(r.capacity, [&](auto... out) {
    return xgb_booster_predict_from_columns(
        m.booster, r.output, r.range.begin, r.range.end, columns.data(),
        columns.size(), nrow, r.missing, r.margin, r.n_margin, out...);
  });
}

inline Prediction predict_columns(const Model& m, const Request& r) {
  const Columns columns(m.fixture);
  return predict_columns(m, columns.addresses, m.fixture.nrow, r);
}

inline std::vector<Prediction> predict_in_place(const Model& m,
                                                const Request& r) {
  return {predict_dense(m, r), predict_csr(m, all_values(m.fixture), r),
          predict_columns(m, r)};
}

using Call = std::function<Prediction()>;

inline std::vector<Call> in_place_calls(const Model& m, const Request& r) {
  return {[&m, r] { return predict_dense(m, r); },
          [&m, r] { return predict_csr(m, all_values(m.fixture), r); },
          [&m, r] { return predict_columns(m, r); }};
}

inline std::vector<Call> all_calls(const Model& m, const Request& r) {
  std::vector<Call> calls = in_place_calls(m, r);
  calls.emplace_back([&m, r] { return predict(m, r.output, r.range); });
  return calls;
}

inline void expect_refused(const std::vector<Call>& calls,
                           const std::string& error) {
  for (const Call& call : calls) {
    EXPECT_EQ(call().rc, 1) << error;
    EXPECT_NE(std::string(xgb_last_error()).find(error), std::string::npos)
        << xgb_last_error() << "\nexpected: " << error;
  }
}

// The DMatrix is the oracle.
inline Prediction predict_dmatrix(const Model& m, const Request& r) {
  xgb_dmatrix_t h = make_train_matrix(m.fixture);
  if (r.margin) {
    const std::string json =
        array_interface(reinterpret_cast<std::uintptr_t>(r.margin), "<f4",
                        {m.fixture.nrow, r.n_margin / m.fixture.nrow});
    EXPECT_EQ(
        xgb_dmatrix_set_info_from_interface(h, "base_margin", json.c_str()), 0);
  }
  Prediction out = predict(m, r.output, r.range, 1000, h);
  EXPECT_EQ(out.rc, 0) << xgb_last_error();
  xgb_dmatrix_free(h);
  return out;
}

inline void expect_same(const Prediction& actual, const Prediction& expected,
                        float tolerance = 0.0f) {
  EXPECT_EQ(actual.rc, 0) << xgb_last_error();
  EXPECT_EQ(actual.shape, expected.shape);
  ASSERT_EQ(actual.values.size(), expected.values.size());
  for (std::size_t i = 0; i < actual.values.size(); ++i) {
    EXPECT_NEAR(actual.values[i], expected.values[i], tolerance) << i;
  }
}

}  // namespace xgbcompat_test_support
