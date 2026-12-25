#include <gtest/gtest.h>
#include <sys/resource.h>
#include <xgboost/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

TEST(XgbBoosterTest, CreateFreeRoundTrip) {
  xgb_booster_t b = xgb_booster_create(nullptr, 0);
  ASSERT_NE(b, nullptr) << "last error: " << xgb_last_error();
  EXPECT_EQ(xgb_booster_free(b), 0) << "last error: " << xgb_last_error();
  EXPECT_EQ(xgb_booster_free(nullptr), 0);
}

TEST(XgbBoosterTest, CreateWithCacheRoundTrip) {
  const auto f = make_regression_fixture();
  xgb_dmatrix_t dtrain = make_train_matrix(f);
  ASSERT_NE(dtrain, nullptr);
  const xgb_dmatrix_t cache[] = {dtrain};
  xgb_booster_t b = xgb_booster_create(cache, 1);
  ASSERT_NE(b, nullptr) << "last error: " << xgb_last_error();
  xgb_booster_free(b);
  xgb_dmatrix_free(dtrain);
}

TEST(XgbBoosterTest, CacheLenWithoutPointerIsError) {
  xgb_booster_t b = xgb_booster_create(nullptr, 1);
  EXPECT_EQ(b, nullptr);
  EXPECT_FALSE(std::string(xgb_last_error()).empty());
}

TEST(XgbBoosterTest, SetParamSuccess) {
  xgb_booster_t b = xgb_booster_create(nullptr, 0);
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(xgb_booster_set_param(b, "objective", "reg:squarederror"), 0);
  EXPECT_EQ(xgb_booster_set_param(b, "max_depth", "3"), 0);
  EXPECT_EQ(xgb_booster_set_param(b, "verbosity", "0"), 0);
  xgb_booster_free(b);
}

TEST(XgbBoosterTest, LifecycleQueriesResetAndSlice) {
  TrainedModel m = train_small_regressor(8);
  ASSERT_NE(m.booster, nullptr);
  ASSERT_NE(m.dtrain, nullptr);

  int rounds = 0;
  ASSERT_EQ(xgb_booster_boosted_rounds(m.booster, &rounds), 0)
      << "last error: " << xgb_last_error();
  EXPECT_EQ(rounds, 8);

  std::uint64_t n_features = 0;
  ASSERT_EQ(xgb_booster_num_feature(m.booster, &n_features), 0)
      << "last error: " << xgb_last_error();
  EXPECT_EQ(n_features, 3u);

  xgb_booster_t sliced = xgb_booster_slice(m.booster, 0, 3, 1);
  ASSERT_NE(sliced, nullptr) << "last error: " << xgb_last_error();
  int sliced_rounds = 0;
  ASSERT_EQ(xgb_booster_boosted_rounds(sliced, &sliced_rounds), 0)
      << "last error: " << xgb_last_error();
  EXPECT_EQ(sliced_rounds, 3);

  ASSERT_EQ(xgb_booster_reset(m.booster), 0)
      << "last error: " << xgb_last_error();

  xgb_booster_free(sliced);
  xgb_booster_free(m.booster);
  xgb_dmatrix_free(m.dtrain);
}

// What the slice of a booster of every kind holds.
struct Contents {
  std::string model;
  std::string config;
  std::vector<std::vector<float>> predictions;

  bool operator==(const Contents&) const = default;
};

Contents contents(xgb_booster_t booster, const Model& source) {
  Contents out;
  bst_ulong length = 0;
  const char* bytes = nullptr;
  EXPECT_EQ(XGBoosterSaveModelToBuffer(booster, R"({"format":"json"})", &length,
                                       &bytes),
            0);
  out.model.assign(bytes, length);
  EXPECT_EQ(XGBoosterSaveJsonConfig(booster, &length, &bytes), 0);
  out.config.assign(bytes, length);
  for (const int output : {XGB_OUTPUT_VALUE, XGB_OUTPUT_MARGIN}) {
    out.predictions.push_back(predicted(1000, [&](auto... result) {
                                return xgb_booster_predict(booster, output, 0,
                                                           0, source.dtrain, 0,
                                                           result...);
                              }).values);
  }
  return out;
}

const Kind kMultiOutputTrees = {
    "gbtree", 3, 4, {{"multi_strategy", "multi_output_tree"}}};

// XGBoost's own slice is the oracle, while its source exists.
TEST(XgbBoosterTest, ASliceHasAllThatXGBoostGivesIt) {
  for (const Kind& kind :
       {Kind{"gbtree", 1, 4}, Kind{"gbtree", 3, 4},
        Kind{"gbtree", 1, 4, {{"num_parallel_tree", "2"}, {"max_bin", "7"}}},
        kMultiOutputTrees, Kind{"dart", 1, 4, kDropTrees}}) {
    SCOPED_TRACE(kind.booster + " of " + std::to_string(kind.outputs));
    const Model m(kind);
    m.set("eval_metric", kind.outputs > 1 ? "merror" : "mae");
    for (const char* key : {"owner", "best_iteration", "best_score"}) {
      ASSERT_EQ(xgb_booster_set_attr(m.booster, key, "1"), 0);
    }
    const char* names[] = {"a", "b", "c"};
    const char* types[] = {"float", "int", "q"};
    ASSERT_EQ(xgb_booster_set_str_feature_info(m.booster, "feature_name",
                                               &names[0], 3),
              0);
    ASSERT_EQ(xgb_booster_set_str_feature_info(m.booster, "feature_type",
                                               &types[0], 3),
              0);
    for (const int step : {1, 2}) {
      BoosterHandle theirs = nullptr;
      ASSERT_EQ(XGBoosterSlice(m.booster, 1, 3, step, &theirs), 0);
      xgb_booster_t ours = xgb_booster_slice(m.booster, 1, 3, step);
      ASSERT_NE(ours, nullptr) << xgb_last_error();
      const Contents expected = contents(theirs, m);
      EXPECT_EQ(contents(ours, m), expected);
      EXPECT_NE(expected.model.find("owner"), std::string::npos);
      EXPECT_EQ(expected.model.find("best_iteration"), std::string::npos);
      if (step == 1) {
        EXPECT_EQ(expected.predictions[0],
                  predict(m, XGB_OUTPUT_VALUE, {1, 3}).values);
      }
      // Otherwise the two draw their dropped trees from one generator in turn.
      for (const auto booster : {theirs, ours}) {
        ASSERT_EQ(xgb_booster_set_param(booster, "seed_per_iteration", "1"), 0);
        ASSERT_EQ(xgb_booster_update_one_iter(booster, 3, m.dtrain), 0)
            << xgb_last_error();
      }
      EXPECT_EQ(contents(ours, m), contents(theirs, m));
      XGBoosterFree(theirs);
      xgb_booster_free(ours);
    }
  }
}

TEST(XgbBoosterTest, ASliceThatEndsAtZeroHasTheRoundsUpToTheLast) {
  for (const Kind& kind : {Kind{"gbtree", 1, 4}, kMultiOutputTrees,
                           Kind{"dart", 1, 4, kDropTrees}}) {
    SCOPED_TRACE(kind.booster);
    const Model m(kind);
    xgb_booster_t to_zero = xgb_booster_slice(m.booster, 1, 0, 1);
    xgb_booster_t to_last = xgb_booster_slice(m.booster, 1, 4, 1);
    ASSERT_NE(to_zero, nullptr) << xgb_last_error();
    EXPECT_EQ(contents(to_zero, m), contents(to_last, m));
    EXPECT_EQ(contents(to_zero, m).predictions[0],
              predict(m, XGB_OUTPUT_VALUE, {1, 4}).values);
    xgb_booster_free(to_zero);
    xgb_booster_free(to_last);
  }
}

TEST(XgbBoosterTest, ASliceOutlivesItsSource) {
  const Model reader(1);
  for (int i = 0; i < 20; ++i) {
    std::vector<float> expected;
    xgb_booster_t slice = nullptr;
    {
      const Model source(kMultiOutputTrees);
      slice = xgb_booster_slice(source.booster, 1, 3, 1);
      ASSERT_NE(slice, nullptr) << xgb_last_error();
      expected = predict(source, XGB_OUTPUT_VALUE, {1, 3}).values;
    }
    // These take the memory of the source.
    const Model other(1);
    const Model another(3);
    ASSERT_EQ(predict_with_dmatrix(slice, reader.dtrain, 24), expected);
    xgb_booster_free(slice);
  }
}

}  // namespace
