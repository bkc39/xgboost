#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

TEST(XgbBoosterTest, TrainAndPredictFitsTrainingData) {
  const auto f = make_regression_fixture();
  xgb_dmatrix_t dtrain = make_train_matrix(f);
  ASSERT_NE(dtrain, nullptr);
  const xgb_dmatrix_t cache[] = {dtrain};
  xgb_booster_t b = xgb_booster_create(cache, 1);
  ASSERT_NE(b, nullptr);

  ASSERT_EQ(xgb_booster_set_param(b, "objective", "reg:squarederror"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "max_depth", "3"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "eta", "0.1"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "verbosity", "0"), 0);

  for (int iter = 0; iter < 50; ++iter) {
    ASSERT_EQ(xgb_booster_update_one_iter(b, iter, dtrain), 0)
        << "iter " << iter << " err=" << xgb_last_error();
  }

  const std::vector<float> preds = predict_with_dmatrix(b, dtrain, f.nrow);
  ASSERT_EQ(preds.size(), f.nrow) << "last error: " << xgb_last_error();

  double sq_err = 0.0;
  for (std::size_t i = 0; i < f.labels.size(); ++i) {
    const double d = preds[i] - f.labels[i];
    sq_err += d * d;
  }
  const double mse = sq_err / static_cast<double>(f.labels.size());
  EXPECT_LT(mse, 3.0) << "training MSE too high: " << mse;

  xgb_booster_free(b);
  xgb_dmatrix_free(dtrain);
}

struct ShapeCase {
  int output;
  std::vector<std::uint64_t> one;
  std::vector<std::uint64_t> three;
};

TEST(XgbBoosterTest, PredictReportsTheShapeOfEveryOutput) {
  const std::vector<ShapeCase> cases = {
      {XGB_OUTPUT_VALUE, {8}, {8, 3}},
      {XGB_OUTPUT_MARGIN, {8}, {8, 3}},
      {XGB_OUTPUT_CONTRIBS, {8, 4}, {8, 3, 4}},
      {XGB_OUTPUT_APPROX_CONTRIBS, {8, 4}, {8, 3, 4}},
      {XGB_OUTPUT_INTERACTIONS, {8, 4, 4}, {8, 3, 4, 4}},
      {XGB_OUTPUT_APPROX_INTERACTIONS, {8, 4, 4}, {8, 3, 4, 4}},
      {XGB_OUTPUT_LEAF, {8, 2}, {8, 6}}};
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model m(outputs);
    for (const auto& [output, one, three] : cases) {
      const auto& shape = outputs == 1 ? one : three;
      const Prediction full = predict(m, output);
      EXPECT_EQ(full.rc, 0) << output << xgb_last_error();
      EXPECT_EQ(full.shape, shape) << output;

      const Prediction small = predict(m, output, {}, full.values.size() - 1);
      EXPECT_EQ(small.rc, 2) << output;
      EXPECT_EQ(small.shape, shape) << output;
      for (const float v : small.values) {
        EXPECT_EQ(v, -42.0f) << output;
      }

      const Prediction exact = predict(m, output, {}, full.values.size());
      EXPECT_EQ(exact.rc, 0) << output;
      EXPECT_EQ(exact.values, full.values) << output;
    }
  }
}

TEST(XgbBoosterTest, PredictRefusesInvalidArguments) {
  const Model m(1);
  std::uint64_t shape[XGB_MAX_PREDICTION_DIM] = {};
  std::uint64_t dim = 0;
  const auto call = [&](std::uint64_t capacity, float* out,
                        std::uint64_t* out_shape, std::uint64_t* out_dim) {
    return xgb_booster_predict(m.booster, XGB_OUTPUT_VALUE, 0, 0, m.dtrain, 0,
                               capacity, out, out_shape, out_dim);
  };
  EXPECT_EQ(call(0, nullptr, shape, &dim), 2);
  EXPECT_EQ(dim, 1u);
  EXPECT_EQ(shape[0], 8u);
  EXPECT_EQ(call(8, nullptr, shape, &dim), 1);
  EXPECT_STREQ(xgb_last_error(), "xgb_booster_predict: invalid argument");
  float out[8] = {};
  EXPECT_EQ(call(8, out, nullptr, &dim), 1);
  EXPECT_EQ(call(8, out, shape, nullptr), 1);
  EXPECT_EQ(xgb_booster_predict_from_columnar(m.booster, XGB_OUTPUT_VALUE, 0, 0,
                                              nullptr, 8, -1.0f, nullptr, 0, 8,
                                              out, shape, &dim),
            1);
  EXPECT_STREQ(xgb_last_error(),
               "xgb_booster_predict_from_columnar: invalid argument");
  for (const int output : {-1, 7}) {
    EXPECT_EQ(predict(m, output).rc, 1);
    EXPECT_EQ(xgb_last_error(),
              "invalid argument: there is no output " + std::to_string(output));
  }
}

}  // namespace
