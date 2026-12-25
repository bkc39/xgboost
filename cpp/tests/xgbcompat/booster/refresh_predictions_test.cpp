#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

// Multi-output trees are for several outputs only, as are multi-class ones.
const std::vector<Kind> kKinds = {
    {"gbtree", 1, 4},
    {"gbtree", 1, 4, {{"tree_method", "exact"}}},
    {"gbtree", 1, 4, {{"tree_method", "approx"}}},
    {"gbtree", 1, 4, {{"num_parallel_tree", "2"}, {"subsample", "0.7"}}},
    {"gbtree", 1, 0, {{"base_score", "0.25"}}},
    {"gbtree", 3, 4},
    {"gbtree", 3, 4, {{"multi_strategy", "multi_output_tree"}}},
    {"dart", 1, 4, kDropTrees},
    {"dart", 1, 0, {{"base_score", "0.25"}}},
    {"gblinear", 1, 4},
    {"gblinear", 1, 0, {{"base_score", "0.25"}}}};

void set_margin(xgb_dmatrix_t dmat, const std::vector<float>& margin,
                std::uint64_t rows) {
  const std::string json =
      array_interface(reinterpret_cast<std::uintptr_t>(margin.data()), "<f4",
                      {rows, margin.size() / rows});
  ASSERT_EQ(
      xgb_dmatrix_set_info_from_interface(dmat, "base_margin", json.c_str()), 0)
      << xgb_last_error();
}

// `from` predicts from a DMatrix that no booster has used.
void expect_fresh(const Model& m, const Model& from) {
  xgb_dmatrix_t fresh = make_train_matrix(m.fixture);
  set_margin(fresh, m.margin, m.fixture.nrow);
  for (const int output : {XGB_OUTPUT_VALUE, XGB_OUTPUT_MARGIN}) {
    const Prediction actual = predict(m, output);
    EXPECT_EQ(actual.rc, 0) << xgb_last_error();
    EXPECT_EQ(actual.values, predict(from, output, {}, 1000, fresh).values);
  }
  xgb_dmatrix_free(fresh);
}

std::string describe(const Kind& kind) {
  std::string out = kind.booster + " of " + std::to_string(kind.outputs) +
                    ", rounds " + std::to_string(kind.rounds);
  for (const auto& [key, value] : kind.params) {
    out.append(", ").append(key).append(" ").append(value);
  }
  return out;
}

TEST(XgbBoosterTest, RefreshedPredictionsStartFromTheNewMargin) {
  for (const Kind& kind : kKinds) {
    SCOPED_TRACE(describe(kind));
    const Model m(kind);
    const Prediction before = predict(m, XGB_OUTPUT_VALUE);
    set_margin(m.dtrain, m.margin, m.fixture.nrow);
    ASSERT_EQ(xgb_booster_refresh_predictions(m.booster, m.dtrain), 0)
        << xgb_last_error();
    EXPECT_NE(predict(m, XGB_OUTPUT_VALUE).values, before.values);
    expect_fresh(m, m);
  }
}

// A round with given gradients adds its tree to the predictions it finds.
TEST(XgbBoosterTest, GivenGradientsTrainAfterARefresh) {
  for (const Kind& kind : kKinds) {
    SCOPED_TRACE(describe(kind));
    const Model m(kind);
    predict(m, XGB_OUTPUT_VALUE);
    set_margin(m.dtrain, m.margin, m.fixture.nrow);
    ASSERT_EQ(xgb_booster_refresh_predictions(m.booster, m.dtrain), 0)
        << xgb_last_error();
    const std::vector<float> hess(m.margin.size(), 1.0f);
    ASSERT_EQ(xgb_booster_train_one_iter(m.booster, m.dtrain, kind.rounds,
                                         m.margin.data(), hess.data(),
                                         m.fixture.nrow, kind.outputs),
              0)
        << xgb_last_error();
    expect_fresh(m, m);
  }
}

TEST(XgbBoosterTest, RefreshReportsItsErrors) {
  const Model m(1);
  for (const auto& [booster, dmat] :
       {std::pair<void*, void*>{nullptr, m.dtrain}, {m.booster, nullptr}}) {
    EXPECT_EQ(xgb_booster_refresh_predictions(booster, dmat), 1);
    EXPECT_STREQ(xgb_last_error(),
                 "xgb_booster_refresh_predictions: invalid argument");
  }
  set_margin(m.dtrain, std::vector<float>(16, 1.0f), 8);
  EXPECT_EQ(xgb_booster_refresh_predictions(m.booster, m.dtrain), 1);
  EXPECT_NE(std::string(xgb_last_error()).find("Invalid shape of base_margin"),
            std::string::npos)
      << xgb_last_error();
}

}  // namespace
