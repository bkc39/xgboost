#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

TEST(XgbBoosterTest, TrainOneIterWithCustomSquaredErrorObjective) {
  const auto f = make_regression_fixture();
  xgb_dmatrix_t dtrain = make_train_matrix(f);
  ASSERT_NE(dtrain, nullptr);
  const xgb_dmatrix_t cache[] = {dtrain};
  xgb_booster_t b = xgb_booster_create(cache, 1);
  ASSERT_NE(b, nullptr) << "last error: " << xgb_last_error();
  ASSERT_EQ(xgb_booster_set_param(b, "max_depth", "3"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "eta", "0.2"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "verbosity", "0"), 0);

  std::vector<float> initial = predict_with_dmatrix(b, dtrain, f.nrow);
  const auto mse = [&](const std::vector<float>& preds) {
    double total = 0.0;
    for (std::size_t i = 0; i < f.labels.size(); ++i) {
      const double d = preds[i] - f.labels[i];
      total += d * d;
    }
    return total / static_cast<double>(f.labels.size());
  };
  const double initial_mse = mse(initial);

  std::vector<float> grad(f.nrow, 0.0f);
  std::vector<float> hess(f.nrow, 1.0f);
  for (int iter = 0; iter < 20; ++iter) {
    const std::vector<float> preds = predict_with_dmatrix(b, dtrain, f.nrow);
    for (std::size_t i = 0; i < f.nrow; ++i) {
      grad[i] = preds[i] - f.labels[i];
      hess[i] = 1.0f;
    }
    ASSERT_EQ(xgb_booster_train_one_iter(b, dtrain, iter, grad.data(),
                                         hess.data(), f.nrow, 1),
              0)
        << "last error: " << xgb_last_error();
  }

  const std::vector<float> trained = predict_with_dmatrix(b, dtrain, f.nrow);
  const double trained_mse = mse(trained);
  EXPECT_LT(trained_mse, initial_mse);
  EXPECT_LT(trained_mse, 3.0);

  xgb_booster_free(b);
  xgb_dmatrix_free(dtrain);
}

TEST(XgbBoosterTest, SetParamsTakesParametersThatNeedEachOther) {
  xgb_booster_t b = xgb_booster_create(nullptr, 0);
  ASSERT_NE(b, nullptr) << xgb_last_error();
  EXPECT_EQ(xgb_booster_set_param(b, "objective", "multi:softprob"), 1);
  EXPECT_EQ(xgb_booster_free(b), 0);

  b = xgb_booster_create(nullptr, 0);
  EXPECT_EQ(
      xgb_booster_set_params(
          b,
          R"({"params":[["objective","multi:softprob"],["num_class","3"]]})"),
      0)
      << xgb_last_error();
  EXPECT_EQ(xgb_booster_set_params(b, R"({"params":[["max_depth","a"]]})"), 1);
  for (const auto& [handle, params] :
       {std::pair<void*, const char*>{nullptr, "{}"}, {b, nullptr}}) {
    EXPECT_EQ(xgb_booster_set_params(handle, params), 1);
    EXPECT_STREQ(xgb_last_error(), "xgb_booster_set_params: invalid argument");
  }
  EXPECT_EQ(xgb_booster_free(b), 0);
}

TEST(XgbBoosterTest, TrainOneIterTakesGradientsOfEveryOutput) {
  const auto f = make_regression_fixture();
  xgb_dmatrix_t dtrain = make_train_matrix(f);
  ASSERT_NE(dtrain, nullptr);
  xgb_booster_t b = xgb_booster_create(&dtrain, 1);
  ASSERT_NE(b, nullptr) << xgb_last_error();
  ASSERT_EQ(xgb_booster_set_param(b, "num_class", "3"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "max_depth", "1"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "eta", "1"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "lambda", "0"), 0);

  std::vector<float> grad(f.nrow * 3);
  const std::vector<float> hess(f.nrow * 3, 1.0f);
  for (std::size_t i = 0; i < grad.size(); ++i) {
    grad[i] = static_cast<float>(i % 3) + 1.0f;
  }
  const auto margins = [&] {
    return predicted(24, [&](auto... out) {
      return xgb_booster_predict(b, XGB_OUTPUT_MARGIN, 0, 0, dtrain, 0, out...);
    });
  };
  // The model has 3 outputs.
  EXPECT_EQ(xgb_booster_train_one_iter(b, dtrain, 0, grad.data(), hess.data(),
                                       f.nrow, 1),
            1);
  EXPECT_EQ(xgb_booster_train_one_iter(b, dtrain, 0, grad.data(), hess.data(),
                                       f.nrow, 2),
            1);
  EXPECT_EQ(xgb_booster_train_one_iter(b, dtrain, 0, grad.data(), hess.data(),
                                       f.nrow / 2, 3),
            1);
  EXPECT_EQ(
      xgb_booster_train_one_iter(b, dtrain, 0, nullptr, hess.data(), f.nrow, 3),
      1);
  EXPECT_STREQ(xgb_last_error(), "invalid argument: grad is null");
  EXPECT_EQ(xgb_booster_train_one_iter(b, dtrain, 0, grad.data(), hess.data(),
                                       UINT64_MAX, 3),
            1);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: the size of grad overflows");
  int rounds = -1;
  ASSERT_EQ(xgb_booster_boosted_rounds(b, &rounds), 0) << xgb_last_error();
  EXPECT_EQ(rounds, 0);

  ASSERT_EQ(xgb_booster_train_one_iter(b, dtrain, 0, grad.data(), hess.data(),
                                       f.nrow, 3),
            0)
      << xgb_last_error();
  const Prediction after = margins();
  ASSERT_EQ(after.shape, (std::vector<std::uint64_t>{f.nrow, 3}));
  for (std::size_t i = 0; i < grad.size(); ++i) {
    EXPECT_FLOAT_EQ(after.values[i], 0.5f - grad[i]) << "i=" << i;
  }

  xgb_booster_free(b);
  xgb_dmatrix_free(dtrain);
}

}  // namespace
