#include "xgbcompat/support/inplace_prediction.hpp"

#include <gtest/gtest.h>
#include <sys/resource.h>

#include <cstdint>
#include <limits>
#include <locale>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

const std::vector<Kind> kTreeKinds = {
    {"gbtree", 1, 4},
    {"gbtree", 3, 4},
    {"gbtree", 1, 4, {{"num_parallel_tree", "2"}, {"subsample", "0.7"}}},
    {"gbtree", 3, 4, {{"multi_strategy", "multi_output_tree"}}},
    {"dart", 1, 4, kDropTrees},
    {"dart", 3, 4, kDropTrees}};

TEST(XgbBoosterTest, InplacePredictionsMatchDMatrix) {
  for (const Kind& kind : kTreeKinds) {
    SCOPED_TRACE(kind.booster + " of " + std::to_string(kind.outputs));
    const Model m(kind);
    for (const int output : {XGB_OUTPUT_VALUE, XGB_OUTPUT_MARGIN}) {
      for (const Range range : {Range{0, 0}, Range{0, 1}, Range{0, 4},
                                Range{1, 3}, Range{3, 4}, Range{2, 0}}) {
        SCOPED_TRACE(std::to_string(output) + ", rounds " +
                     std::to_string(range.begin) + " to " +
                     std::to_string(range.end));
        const Request request{.output = output, .range = range};
        const Prediction plain = predict_dmatrix(m, request);
        for (const Prediction& p : predict_in_place(m, request)) {
          expect_same(p, plain);
        }
        const Request shift = request.with_margin(m.margin);
        const Prediction shifted = predict_dmatrix(m, shift);
        ASSERT_NE(shifted.values, plain.values);
        for (const Prediction& p : predict_in_place(m, shift)) {
          expect_same(p, shifted);
        }
        // Nothing of a margin is left for the next call.
        for (const Prediction& p : predict_in_place(m, request)) {
          expect_same(p, plain);
        }
      }
    }
  }
}

TEST(XgbBoosterTest, InplacePredictionReportsASmallBuffer) {
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model m(outputs);
    const Request request = Request{.capacity = 7}.with_margin(m.margin);
    for (const Prediction& small : predict_in_place(m, request)) {
      EXPECT_EQ(small.rc, 2);
      EXPECT_EQ(small.shape, predict(m, XGB_OUTPUT_VALUE).shape);
      EXPECT_EQ(small.values, std::vector<float>(7, -42.0f));
    }
  }
}

// Without dropped trees, dart is gbtree.
TEST(XgbBoosterTest, ABaseMarginOnADMatrixShiftsDartOnce) {
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model dart(Kind{"dart", outputs, 4});
    const Model gbtree(Kind{"gbtree", outputs, 4});
    for (const Range range : {Range{0, 0}, Range{1, 3}}) {
      const Request request =
          Request{.output = XGB_OUTPUT_MARGIN, .range = range}.with_margin(
              dart.margin);
      expect_same(predict_dmatrix(dart, request),
                  predict_dmatrix(gbtree, request), 1e-5f);
    }
  }
}

TEST(XgbBoosterTest, PredictionRefusesARangeWithoutRounds) {
  std::vector<Kind> kinds = kTreeKinds;
  kinds.push_back({"gblinear", 1, 4});
  constexpr std::uint64_t kTwoTo32 = std::uint64_t{1} << 32;
  for (const Kind& kind : kinds) {
    const Model m(kind);
    for (const Range range :
         {Range{4, 4}, Range{3, 3}, Range{4, 0}, Range{3, 1}, Range{0, 5},
          Range{5, 0}, Range{4, 5}, Range{kTwoTo32, kTwoTo32 + 1},
          Range{0, kTwoTo32 + 1}, Range{1, UINT64_MAX}, Range{UINT64_MAX, 0}}) {
      expect_refused(all_calls(m, {.range = range}),
                     "invalid argument: iteration range (" +
                         std::to_string(range.begin) + ", " +
                         std::to_string(range.end) +
                         ") is empty or past the last of 4 boosted rounds");
    }
  }
}

TEST(XgbBoosterTest, OutputsThatXGBoostStartsAtTheFirstRoundRefuseOthers) {
  for (const Kind& kind :
       {Kind{"gbtree", 1, 4}, Kind{"dart", 1, 4, kDropTrees}}) {
    const Model m(kind);
    for (const int output : {XGB_OUTPUT_CONTRIBS, XGB_OUTPUT_APPROX_CONTRIBS,
                             XGB_OUTPUT_INTERACTIONS, XGB_OUTPUT_LEAF}) {
      EXPECT_NE(predict(m, output, {0, 2}).values, predict(m, output).values);
      for (const Range range : {Range{2, 4}, Range{2, 0}}) {
        expect_refused({[&] { return predict(m, output, range); }},
                       "invalid argument: iteration range (2, " +
                           std::to_string(range.end) + ") does not begin at 0");
      }
    }
  }
}

TEST(XgbBoosterTest, OnlyValuesAndMarginsArePredictedInPlace) {
  const Model m(1);
  for (const int output : {-1, 2, 3, 4, 5, 6, 7}) {
    expect_refused(in_place_calls(m, {.output = output}),
                   "invalid argument: output " + std::to_string(output) +
                       " needs a DMatrix");
  }
}

TEST(XgbBoosterTest, AModelWithoutRoundsPredictsOnceTrainingStartsIt) {
  for (const std::string booster : {"gbtree", "dart"}) {
    const Model m(Kind{booster, 1, 0, {{"base_score", "0.25"}}});
    expect_refused(all_calls(m, {}), "Model is not yet initialized");
    const Prediction training = predicted(1000, [&](auto... out) {
      return xgb_booster_predict(m.booster, XGB_OUTPUT_VALUE, 0, 0, m.dtrain, 1,
                                 out...);
    });
    EXPECT_EQ(training.values, std::vector<float>(8, 0.25f))
        << xgb_last_error();
    for (const Call& call : all_calls(m, {})) {
      EXPECT_EQ(call().values, std::vector<float>(8, 0.25f))
          << xgb_last_error();
    }
    for (const Prediction& p :
         predict_in_place(m, Request{}.with_margin(m.margin))) {
      EXPECT_EQ(p.values, m.margin) << xgb_last_error();
    }
    const Prediction leaves = predict(m, XGB_OUTPUT_LEAF);
    EXPECT_EQ(leaves.rc, 0) << xgb_last_error();
    EXPECT_EQ(leaves.shape, (std::vector<std::uint64_t>{8, 0}));
    EXPECT_EQ(predict(m, XGB_OUTPUT_VALUE, {0, 1}).rc, 1);
  }
}

TEST(XgbBoosterTest, GblinearPredictsWithAllItsRounds) {
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model m(Kind{"gblinear", outputs, 4});
    for (const int output :
         {XGB_OUTPUT_VALUE, XGB_OUTPUT_MARGIN, XGB_OUTPUT_CONTRIBS}) {
      expect_same(predict(m, output, {0, 4}), predict(m, output));
      expect_refused({[&] { return predict(m, output, {0, 2}); }},
                     "invalid argument: iteration range (0, 2) leaves out some "
                     "of the 4 rounds, which a gblinear booster cannot");
    }
    expect_refused(in_place_calls(m, {}), "Inplace predict is not supported");
  }
}

// The text of a parameter cannot pass for the booster.
TEST(XgbBoosterTest, OnlyTheBoosterParameterNamesTheBooster) {
  const Model m(1);
  m.set("interaction_constraints", R"([["\"booster\":\"dart\""]])");
  xgb_booster_set_param(m.booster, "\"booster\":\"dart\"",
                        "\"booster\":\"dart\"");
  const Request shift = Request{}.with_margin(m.margin);
  for (const Prediction& p : predict_in_place(m, shift)) {
    expect_same(p, predict_dmatrix(m, shift));
  }
}

TEST(XgbBoosterTest, InplacePredictionTakesEveryMissingValue) {
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  // Low values predict 0, high ones 1, and missing ones the last two labels.
  const std::vector<float> values = {-5.0f, -5.0f, 5.0f, 5.0f, kNaN, kNaN};
  for (const float label : {0.0f, 1.0f}) {
    Model m(Kind{.rounds = 1},
            {values, {0.0f, 0.0f, 1.0f, 1.0f, label, label}, 6, 1});
    const auto first = [&](float value, float missing) {
      m.fixture.features[0] = value;
      std::vector<float> predictions;
      for (const Prediction& p : predict_in_place(m, {.missing = missing})) {
        EXPECT_EQ(p.rc, 0) << xgb_last_error();
        predictions.push_back(p.values.at(0));
      }
      return predictions;
    };
    const auto missing_prediction = first(kNaN, kNaN);
    int distinguished = 0;
    for (const float missing :
         {0.1f, 1.0f / 3.0f, 0.0f, -7.0f, 1e9f, 16777217.0f, -123456.789f,
          1.17549435e-38f, 1e-45f, 3.40282347e38f, kInfinity, -kInfinity}) {
      EXPECT_EQ(first(missing, missing), missing_prediction) << missing;
      distinguished += first(missing, kNaN) != missing_prediction ? 1 : 0;
    }
    EXPECT_GE(distinguished, 4) << label;
  }
}

TEST(XgbBoosterTest, InplacePredictionRefusesABaseMarginOfTheWrongSize) {
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model m(outputs);
    const Prediction plain = predict(m, XGB_OUTPUT_VALUE);
    const std::vector<float> floats(100, 1.0f);
    const auto refuses = [&](const float* margin, std::uint64_t length,
                             const std::string& error) {
      expect_refused(in_place_calls(m, {.margin = margin, .n_margin = length}),
                     error);
      expect_same(predict_dense(m, {}), plain);
    };
    for (const std::uint64_t length : {0u, 1u, 7u, 9u, 23u}) {
      refuses(floats.data(), length,
              "invalid argument: base_margin has length " +
                  std::to_string(length) + ", but there are 8 rows");
    }
    refuses(nullptr, 8 * outputs, "invalid argument: base_margin is null");
    refuses(floats.data(), 16, "Invalid shape of base_margin");
    refuses(floats.data(), outputs == 1 ? 24u : 8u,
            "Invalid shape of base_margin");
    const SparseInput no_rows = {{0}, {}, {}, 3};
    EXPECT_EQ(
        predict_csr(m, no_rows, {.margin = floats.data(), .n_margin = 1}).rc,
        1);
    EXPECT_STREQ(xgb_last_error(),
                 "invalid argument: base_margin has length 1, but there are 0 "
                 "rows");
    EXPECT_EQ(
        predict_csr(m, no_rows, {.margin = floats.data(), .n_margin = 0}).rc, 0)
        << xgb_last_error();
  }
}

struct CommaPunctuation : std::numpunct<char> {
  char do_decimal_point() const override {
    return ',';
  }
  char do_thousands_sep() const override {
    return '.';
  }
  std::string do_grouping() const override {
    return "\3";
  }
};

TEST(XgbBoosterTest, InplacePredictionIgnoresTheLocale) {
  const Model m(1);
  const Request request{.missing = 1234.5f};
  const std::locale before = std::locale::global(
      std::locale(std::locale::classic(), new CommaPunctuation));
  const Prediction dense = predict_dense(m, request);
  std::locale::global(before);
  expect_same(dense, predict_dmatrix(m, request));
}

std::int64_t peak_memory() {
  struct rusage usage{};
  EXPECT_EQ(getrusage(RUSAGE_SELF, &usage), 0);
#ifdef __APPLE__
  return usage.ru_maxrss;
#else
  return static_cast<std::int64_t>(usage.ru_maxrss) * 1024;
#endif
}

TEST(XgbBoosterTest, InplacePredictionFreesTheBaseMarginItSets) {
  const Model m(1);
  constexpr std::uint64_t kRows = 100000;
  constexpr int kCalls = 200;
  const std::vector<float> values(kRows * m.fixture.ncol, 1.0f);
  const std::vector<float> margin(kRows * 2, 1.0f);
  std::vector<float> out(kRows);
  std::uint64_t shape[XGB_MAX_PREDICTION_DIM] = {};
  std::uint64_t dim = 0;
  // XGBoost refuses the second one after it has the margin.
  for (const auto& [n_margin, rc] :
       {std::pair{kRows, 0}, std::pair{2 * kRows, 1}}) {
    const auto call = [&, n_margin = n_margin] {
      return xgb_booster_predict_from_dense(
          m.booster, XGB_OUTPUT_VALUE, 0, 0, values.data(), kRows,
          m.fixture.ncol, -1.0f, margin.data(), n_margin, kRows, out.data(),
          shape, &dim);
    };
    ASSERT_EQ(call(), rc) << xgb_last_error();
    const std::int64_t before = peak_memory();
    for (int i = 0; i < kCalls; ++i) {
      ASSERT_EQ(call(), rc);
    }
    // Kept margins would take 80 MB or more.
    EXPECT_LT(peak_memory() - before, std::int64_t{20} << 20) << n_margin;
  }
}

}  // namespace
