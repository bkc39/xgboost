#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xgbcompat/support/inplace_prediction.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

TEST(XgbBoosterTest, PredictFromDenseRefusesNullAndOverflow) {
  const Model m(1);
  const auto predict_values = [&](const float* values, std::uint64_t nrow,
                                  std::uint64_t ncol) {
    return predicted(8, [&](auto... out) {
      return xgb_booster_predict_from_dense(m.booster, XGB_OUTPUT_VALUE, 0, 0,
                                            values, nrow, ncol, -1.0f, nullptr,
                                            0, out...);
    });
  };
  EXPECT_EQ(predict_values(nullptr, 8, 3).rc, 1);
  EXPECT_STREQ(xgb_last_error(), "invalid argument: values is null");
  const float one = 1.0f;
  EXPECT_EQ(predict_values(&one, std::uint64_t{1} << 63, 2).rc, 1);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: the size of values overflows");
  const Prediction none = predict_values(nullptr, 0, 3);
  EXPECT_EQ(none.rc, 0) << xgb_last_error();
  EXPECT_TRUE(none.values.empty());
  EXPECT_EQ(none.shape.at(0), 0u);
}

TEST(XgbBoosterTest, PredictFromColumnsRefusesNullAndOverflow) {
  const Model m(1);
  const Columns columns(m.fixture);
  const auto expect_error = [&](std::vector<const float*> addresses,
                                std::uint64_t nrow, const std::string& error) {
    EXPECT_EQ(predict_columns(m, addresses, nrow, {}).rc, 1);
    EXPECT_EQ(xgb_last_error(), "invalid argument: " + error);
  };
  auto addresses = columns.addresses;
  expect_error({}, 8, "there are no columns");
  expect_error(addresses, (std::uint64_t{1} << 62) + 1,
               "the size of columns[0] overflows");
  addresses[2] = nullptr;
  expect_error(addresses, 8, "columns[2] is null");
  EXPECT_EQ(predicted(8,
                      [&](auto... out) {
                        return xgb_booster_predict_from_columns(
                            m.booster, XGB_OUTPUT_VALUE, 0, 0, nullptr, 3, 8,
                            -1.0f, nullptr, 0, out...);
                      })
                .rc,
            1);
  EXPECT_STREQ(xgb_last_error(), "invalid argument: columns is null");
  addresses = columns.addresses;
  addresses.pop_back();
  EXPECT_EQ(predict_columns(m, addresses, 8, {}).rc, 1);
  EXPECT_NE(std::string(xgb_last_error()).find("Number of columns"),
            std::string::npos)
      << xgb_last_error();
  const Prediction none =
      predict_columns(m, {nullptr, nullptr, nullptr}, 0, {});
  EXPECT_EQ(none.rc, 0) << xgb_last_error();
  EXPECT_TRUE(none.values.empty());
  EXPECT_EQ(none.shape.at(0), 0u);
}

// Rows and columns that differ in number, and one column that serves twice.
TEST(XgbBoosterTest, PredictFromColumnsReadsTheFirstRowsOfEachColumn) {
  Model m(1);
  const Columns columns(m.fixture);
  const Prediction all = predict_columns(m, {});
  Prediction first = predict_columns(m, columns.addresses, 5, {});
  EXPECT_EQ(first.shape, std::vector<std::uint64_t>{5});
  EXPECT_EQ(first.values,
            std::vector<float>(all.values.begin(), all.values.begin() + 5));

  const float* const shared = columns.addresses[1];
  for (std::size_t i = 0; i < m.fixture.nrow; ++i) {
    m.fixture.features[i * 3] = shared[i];
    m.fixture.features[i * 3 + 2] = shared[i];
  }
  expect_same(predict_columns(m, {shared, shared, shared}, 8, {}),
              predict_dense(m, {}));
}

TEST(XgbBoosterTest, PredictFromCSRRefusesMalformedInput) {
  const Model m(1);
  for (const auto& [input, error] : bad_sparse_inputs("ncol")) {
    EXPECT_EQ(predict_csr(m, input, {}).rc, 1) << error;
    EXPECT_EQ(xgb_last_error(), "invalid argument: " + error);
  }
  // Its low 32 bits are the model's 3 features.
  EXPECT_EQ(
      predict_csr(m, {{0, 1}, {3}, {1.0f}, (std::uint64_t{1} << 32) + 3}, {})
          .rc,
      1);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: indices[0] is 3, but ncol is 3");

  const auto shape_of = [&](const SparseInput& in) {
    const Prediction p = predict_csr(m, in, {});
    EXPECT_EQ(p.rc, 0) << xgb_last_error();
    return p.shape;
  };
  using Shape = std::vector<std::uint64_t>;
  EXPECT_EQ(shape_of({{0, 0, 1, 1}, {2}, {1.0f}, 3}), Shape{3});
  EXPECT_EQ(shape_of({{0, 0, 0}, {}, {}, 3}), Shape{2});
  EXPECT_EQ(shape_of({{0}, {}, {}, 3}).at(0), 0u);
}

}  // namespace
