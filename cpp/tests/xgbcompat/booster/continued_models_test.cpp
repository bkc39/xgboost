// Models whose later rounds had other settings than the first.
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/support/saved_models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

std::vector<float> margins(xgb_booster_t booster, const Model& m) {
  const Prediction p = predicted(1000, [&](auto... out) {
    return xgb_booster_predict(booster, XGB_OUTPUT_MARGIN, 0, 0, m.dtrain, 0,
                               out...);
  });
  EXPECT_EQ(p.rc, 0) << xgb_last_error();
  return p.values;
}

// The objective has no say in these gradients, so any labels will do. A model
// that was loaded has to predict first: XGBoost takes its trees for predicted.
int boost_with(xgb_booster_t booster, const Model& m, std::uint64_t outputs) {
  std::vector<float> grad;
  for (std::size_t i = 0; i < m.fixture.nrow * outputs; ++i)
    grad.push_back(static_cast<float>(i * i % 5) - 2.0f);
  const std::vector<float> hess(grad.size(), 1.0f);
  int rounds = 0;
  EXPECT_EQ(xgb_booster_boosted_rounds(booster, &rounds), 0);
  if (rounds > 0) {
    EXPECT_EQ(margins(booster, m).size(), grad.size());
  }
  return xgb_booster_train_one_iter(booster, m.dtrain, rounds, grad.data(),
                                    hess.data(), m.fixture.nrow, outputs);
}

void boost(xgb_booster_t booster, const Model& m, std::uint64_t outputs) {
  EXPECT_EQ(boost_with(booster, m, outputs), 0) << xgb_last_error();
}

int set_params(const Model& m, const Params& params) {
  return xgb_booster_set_params(m.booster, params_json(params).c_str());
}

struct Continued {
  std::string name;
  std::uint64_t first_outputs;
  Params first;
  std::uint64_t outputs;
  Params then;
  int trees;
  int iteration;
  bool first_trees_give_all = false;
};

struct ContinuedModel : Model {
  explicit ContinuedModel(const Continued& c)
      : Model(Kind{"gbtree", c.first_outputs, 0, c.first}) {
    for (int i = 0; i < 2; ++i)
      boost(booster, *this, c.first_outputs);
    // XGBoost keeps the predictions of a booster, and so their number.
    const std::string saved = save(booster, "ubj");
    xgb_booster_free(booster);
    booster = xgb_booster_create(nullptr, 0);
    EXPECT_EQ(load_into(booster, saved, "ubj"), 0) << xgb_last_error();
    EXPECT_EQ(set_params(*this, c.then), 0) << xgb_last_error();
    boost(booster, *this, c.outputs);
  }
};

const Params kThreeClasses = {{"objective", "multi:softprob"},
                              {"num_class", "3"}};

const std::vector<Continued> kContinued = {
    {"binary to 3 classes",
     1,
     {{"objective", "binary:logistic"}},
     3,
     kThreeClasses,
     5,
     3},
    {"3 to 4 classes",
     3,
     {},
     4,
     {{"num_class", "4"}, {"base_score", "0.5"}},
     10,
     4},
    {"1 to 3 targets", 1, {}, 3, {{"num_target", "3"}}, 5, 3},
    {"1 to 3 quantiles",
     1,
     {{"objective", "reg:quantileerror"}, {"quantile_alpha", "0.5"}},
     3,
     {{"quantile_alpha", "[0.1,0.5,0.9]"}, {"num_target", "3"}},
     5,
     3},
    {"dart to 3 classes", 1, kDropTrees, 3, kThreeClasses, 5, 3},
    {"vector leaves to 4 classes",
     3,
     {{"multi_strategy", "multi_output_tree"}},
     4,
     {{"num_class", "4"},
      {"base_score", "0.5"},
      {"multi_strategy", "one_output_per_tree"}},
     6,
     4,
     true},
    {"1 to 3 outputs of 2 parallel trees",
     1,
     {{"num_parallel_tree", "2"}},
     3,
     {{"num_target", "3"}},
     10,
     6},
};

TEST(XgbContinuedModelsTest, AreSavedSlicedAndTrained) {
  for (const Continued& c : kContinued) {
    const ContinuedModel m(c);
    const std::vector<float> expected = margins(m.booster, m);
    for (const auto& format : kFormats) {
      SCOPED_TRACE(c.name + " as " + format);
      xgb_booster_t loaded = xgb_booster_create(nullptr, 0);
      ASSERT_EQ(load_into(loaded, save(m.booster, format), format), 0)
          << xgb_last_error();
      EXPECT_EQ(margins(loaded, m), expected);
      xgb_booster_t slice = xgb_booster_slice(loaded, 1, 3, 1);
      EXPECT_EQ(load(save(slice, format), format), "");
      xgb_booster_free(slice);
      boost(loaded, m, c.outputs);
      EXPECT_EQ(load(save(loaded, format), format), "");
      xgb_booster_free(loaded);
    }
  }
}

const Params kRefresh = {{"process_type", "update"}, {"updater", "refresh"}};

const std::string kProblem =
    "invalid argument: XGBoost cannot update the model: ";
const std::string kSeveralOutputs =
    "a tree gives several outputs (multi_strategy is multi_output_tree)";

TEST(XgbContinuedModelsTest, AreNotUpdatedPastTheirLastTree) {
  for (const Continued& c : kContinued) {
    if (c.first == kDropTrees)
      continue;
    SCOPED_TRACE(c.name);
    const ContinuedModel m(c);
    const std::string before = save(m.booster, "snapshot");
    EXPECT_EQ(set_params(m, {{"process_type", "default"}}), 0)
        << xgb_last_error();
    const auto expect_refused = [&](int status) {
      EXPECT_EQ(status, 1);
      EXPECT_EQ(xgb_last_error(),
                kProblem + (c.first_trees_give_all
                                ? kSeveralOutputs
                                : "it has " + std::to_string(c.trees) +
                                      " trees, but an iteration has " +
                                      std::to_string(c.iteration)));
    };
    expect_refused(set_params(m, kRefresh));
    expect_refused(xgb_booster_set_param(m.booster, "process_type", "update"));
    EXPECT_EQ(save(m.booster, "snapshot"), before);
    boost(m.booster, m, c.outputs);
  }
}

void expect_not_updated(const Model& m, const std::string& problem,
                        std::uint64_t outputs) {
  const std::string before = save(m.booster, "snapshot");
  EXPECT_EQ(set_params(m, kRefresh), 1);
  EXPECT_EQ(xgb_last_error(), kProblem + problem);
  EXPECT_EQ(save(m.booster, "snapshot"), before);
  boost(m.booster, m, outputs);
}

// Two rounds of three trees and one of six have as many as two of six.
TEST(XgbContinuedModelsTest, IterationsOfAnUpdateAreAsLongAsTheFirst) {
  const ContinuedModel m({"1 to 2 outputs of 3 parallel trees",
                          1,
                          {{"num_parallel_tree", "3"}},
                          2,
                          {{"num_target", "2"}},
                          12,
                          6});
  expect_not_updated(m, "iteration 0 has 3 trees, but one of an update has 6",
                     2);
}

TEST(XgbContinuedModelsTest, AModelWithDropoutIsNotUpdated) {
  expect_not_updated(Model(Kind{"dart", 1, 2, kDropTrees}),
                     "dart gave its trees weights", 1);
}

TEST(XgbContinuedModelsTest, AnUpdateTakesOneIterationAtATime) {
  const Model m(Kind{"gbtree", 3, 2, {{"num_parallel_tree", "2"}}});
  Params refresh = kRefresh;
  refresh.emplace_back("num_parallel_tree", "5");
  EXPECT_EQ(set_params(m, refresh), 0) << xgb_last_error();
  boost(m.booster, m, 3);
  EXPECT_EQ(set_params(m, kRefresh), 0) << xgb_last_error();
  boost(m.booster, m, 3);
  EXPECT_EQ(boost_with(m.booster, m, 3), 1);
  EXPECT_NE(std::string(xgb_last_error()).find("No more tree left"),
            std::string::npos);
  int rounds = 0;
  EXPECT_EQ(xgb_booster_boosted_rounds(m.booster, &rounds), 0);
  EXPECT_EQ(rounds, 2);
}

TEST(XgbContinuedModelsTest, TreesWithSeveralOutputsAreNotUpdated) {
  const Params vectors = {{"multi_strategy", "multi_output_tree"}};
  expect_not_updated(Model(Kind{"gbtree", 3, 2, vectors}), kSeveralOutputs, 3);
  const Model scalar(Kind{"gbtree", 3, 3, {}});
  EXPECT_EQ(set_params(scalar, vectors), 0) << xgb_last_error();
  expect_not_updated(scalar, kSeveralOutputs, 3);
  // A model that was loaded does not know its multi_strategy.
  const Model loaded(Kind{"gbtree", 3, 3, vectors});
  const std::string saved = save(loaded.booster, "ubj");
  ASSERT_EQ(load_into(loaded.booster, saved, "ubj"), 0) << xgb_last_error();
  expect_not_updated(loaded, kSeveralOutputs, 3);
}

TEST(XgbContinuedModelsTest, OneOutputIsUpdatedWithAnyStrategy) {
  const Model m(
      Kind{"gbtree", 1, 2, {{"multi_strategy", "multi_output_tree"}}});
  EXPECT_EQ(set_params(m, kRefresh), 0) << xgb_last_error();
  boost(m.booster, m, 1);
}

// XGBoost 3.0 continued a model on data with more features.
TEST(XgbContinuedModelsTest, ATreeMayHaveFewerFeaturesThanTheModel) {
  RegressionFixture data = make_regression_fixture();
  for (std::size_t i = 0; i < data.nrow; ++i)
    data.features[i * data.ncol + 2] = 1.0f;
  const Model m(Kind{}, data);
  for (const auto& format : kFormats) {
    SCOPED_TRACE(format);
    const std::string narrow = with_setting(
        save(m.booster, format), {"num_feature", 0, "2"}, format == "json");
    xgb_booster_t booster = xgb_booster_create(nullptr, 0);
    ASSERT_EQ(load_into(booster, narrow, format), 0) << xgb_last_error();
    EXPECT_EQ(margins(booster, m), margins(m.booster, m));
    EXPECT_EQ(xgb_booster_set_params(booster, params_json(kRefresh).c_str()),
              1);
    EXPECT_STREQ(xgb_last_error(),
                 "invalid argument: XGBoost cannot update the model: tree 0 "
                 "has 2 features, but the model has 3");
    boost(booster, m, 1);
    xgb_booster_free(booster);
  }
}

TEST(XgbContinuedModelsTest, ABoosterWithoutTreesTakesTheParameter) {
  for (const std::string kind : {"gbtree", "dart", "gblinear"}) {
    const Model m(Kind{kind, 1, 0, {}});
    EXPECT_EQ(xgb_booster_set_param(m.booster, "process_type", "update"), 0)
        << kind << xgb_last_error();
  }
}

}  // namespace
