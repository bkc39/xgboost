#include <gtest/gtest.h>
#include <sys/resource.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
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

struct Kind {
  std::string booster = "gbtree";
  std::uint64_t outputs = 1;
  int rounds = 2;
  std::vector<std::pair<std::string, std::string>> params = {};
};

const std::vector<std::pair<std::string, std::string>> kDropTrees = {
    {"rate_drop", "0.5"}, {"one_drop", "1"}, {"seed", "3"}};

struct Range {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

// Handles that the test frees.
struct Model {
  xgb_booster_t booster = nullptr;
  xgb_dmatrix_t dtrain = nullptr;
  RegressionFixture fixture;
  std::vector<float> margin;

  explicit Model(std::uint64_t outputs) : Model(Kind{.outputs = outputs}) {}
  explicit Model(const Kind& kind,
                 RegressionFixture data = make_regression_fixture())
      : fixture(std::move(data)), margin(fixture.nrow * kind.outputs) {
    for (std::size_t i = 0; i < margin.size(); ++i) {
      margin[i] = 0.25f * static_cast<float>(i * i % 7);
    }
    if (kind.outputs > 1) {
      for (std::size_t i = 0; i < fixture.nrow; ++i) {
        fixture.labels[i] = static_cast<float>(i % kind.outputs);
      }
    }
    dtrain = make_train_matrix(fixture);
    booster = xgb_booster_create(&dtrain, 1);
    set("booster", kind.booster);
    set("verbosity", "0");
    set("min_child_weight", "0");
    if (kind.outputs > 1) {
      set("objective", "multi:softprob");
      set("num_class", std::to_string(kind.outputs));
    }
    for (const auto& [key, value] : kind.params) {
      set(key, value);
    }
    for (int i = 0; i < kind.rounds; ++i) {
      EXPECT_EQ(xgb_booster_update_one_iter(booster, i, dtrain), 0)
          << xgb_last_error();
    }
  }
  ~Model() {
    xgb_booster_free(booster);
    xgb_dmatrix_free(dtrain);
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  void set(const std::string& key, const std::string& value) const {
    EXPECT_EQ(xgb_booster_set_param(booster, key.c_str(), value.c_str()), 0);
  }
};

Prediction predict(const Model& m, int output, Range range = {},
                   std::uint64_t capacity = 1000,
                   xgb_dmatrix_t dmat = nullptr) {
  return predicted(capacity, [&](auto... out) {
    return xgb_booster_predict(m.booster, output, range.begin, range.end,
                               dmat ? dmat : m.dtrain, 0, out...);
  });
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
  for (const int output : {-1, 7}) {
    EXPECT_EQ(predict(m, output).rc, 1);
    EXPECT_EQ(xgb_last_error(), "invalid argument: there is no output " +
                                    std::to_string(output));
  }
}

struct Columns {
  std::vector<std::vector<float>> values;
  std::string json;

  explicit Columns(const RegressionFixture& f) {
    values.resize(f.ncol);
    for (std::size_t c = 0; c < f.ncol; ++c) {
      for (std::size_t r = 0; r < f.nrow; ++r) {
        values[c].push_back(f.features[r * f.ncol + c]);
      }
      json +=
          (json.empty() ? "[" : ",") +
          array_interface(reinterpret_cast<std::uintptr_t>(values[c].data()),
                          "<f4", {f.nrow});
    }
    json += "]";
  }
};

SparseInput all_values(const RegressionFixture& f) {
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

Prediction predict_dense(const Model& m, const Request& r) {
  const auto& f = m.fixture;
  return predicted(r.capacity, [&](auto... out) {
    return xgb_booster_predict_from_dense(
        m.booster, r.output, r.range.begin, r.range.end, f.features.data(),
        f.nrow, f.ncol, r.missing, r.margin, r.n_margin, out...);
  });
}

Prediction predict_csr(const Model& m, const SparseInput& in,
                       const Request& r) {
  return predicted(r.capacity, [&](auto... out) {
    return xgb_booster_predict_from_csr(
        m.booster, r.output, r.range.begin, r.range.end, in.indptr.data(),
        in.indptr.size(), in.indices.data(), in.data.data(), in.data.size(),
        in.bound, r.missing, r.margin, r.n_margin, out...);
  });
}

Prediction predict_columnar(const Model& m, std::uint64_t nrow,
                            const Request& r) {
  const Columns columns(m.fixture);
  return predicted(r.capacity, [&](auto... out) {
    return xgb_booster_predict_from_columnar(
        m.booster, r.output, r.range.begin, r.range.end, columns.json.c_str(),
        nrow, r.missing, r.margin, r.n_margin, out...);
  });
}

std::vector<Prediction> predict_in_place(const Model& m, const Request& r) {
  return {predict_dense(m, r), predict_csr(m, all_values(m.fixture), r),
          predict_columnar(m, m.fixture.nrow, r)};
}

using Call = std::function<Prediction()>;

std::vector<Call> in_place_calls(const Model& m, const Request& r) {
  return {[&m, r] { return predict_dense(m, r); },
          [&m, r] { return predict_csr(m, all_values(m.fixture), r); },
          [&m, r] { return predict_columnar(m, m.fixture.nrow, r); }};
}

std::vector<Call> all_calls(const Model& m, const Request& r) {
  std::vector<Call> calls = in_place_calls(m, r);
  calls.emplace_back([&m, r] { return predict(m, r.output, r.range); });
  return calls;
}

void expect_refused(const std::vector<Call>& calls, const std::string& error) {
  for (const Call& call : calls) {
    EXPECT_EQ(call().rc, 1) << error;
    EXPECT_NE(std::string(xgb_last_error()).find(error), std::string::npos)
        << xgb_last_error() << "\nexpected: " << error;
  }
}

// The DMatrix is the oracle.
Prediction predict_dmatrix(const Model& m, const Request& r) {
  xgb_dmatrix_t h = make_train_matrix(m.fixture);
  if (r.margin) {
    const std::string json = array_interface(
        reinterpret_cast<std::uintptr_t>(r.margin), "<f4",
        {m.fixture.nrow, r.n_margin / m.fixture.nrow});
    EXPECT_EQ(
        xgb_dmatrix_set_info_from_interface(h, "base_margin", json.c_str()), 0);
  }
  Prediction out = predict(m, r.output, r.range, 1000, h);
  EXPECT_EQ(out.rc, 0) << xgb_last_error();
  xgb_dmatrix_free(h);
  return out;
}

void expect_same(const Prediction& actual, const Prediction& expected,
                 float tolerance = 0.0f) {
  EXPECT_EQ(actual.rc, 0) << xgb_last_error();
  EXPECT_EQ(actual.shape, expected.shape);
  ASSERT_EQ(actual.values.size(), expected.values.size());
  for (std::size_t i = 0; i < actual.values.size(); ++i) {
    EXPECT_NEAR(actual.values[i], expected.values[i], tolerance) << i;
  }
}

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
    // XGBoost sums the weighted trees of dart in another order in place.
    const float tolerance = kind.booster == "dart" ? 1e-5f : 0.0f;
    for (const int output : {XGB_OUTPUT_VALUE, XGB_OUTPUT_MARGIN}) {
      for (const Range range : {Range{0, 0}, Range{0, 1}, Range{0, 4},
                                Range{1, 3}, Range{3, 4}, Range{2, 0}}) {
        SCOPED_TRACE(std::to_string(output) + ", rounds " +
                     std::to_string(range.begin) + " to " +
                     std::to_string(range.end));
        const Request request{.output = output, .range = range};
        const Prediction plain = predict_dmatrix(m, request);
        for (const Prediction& p : predict_in_place(m, request)) {
          expect_same(p, plain, tolerance);
        }
        const Request shift = request.with_margin(m.margin);
        const Prediction shifted = predict_dmatrix(m, shift);
        ASSERT_NE(shifted.values, plain.values);
        if (kind.booster == "dart") {
          expect_refused(in_place_calls(m, shift),
                         "invalid argument: a dart booster cannot predict in "
                         "place with a base_margin");
        } else {
          for (const Prediction& p : predict_in_place(m, shift)) {
            expect_same(p, shifted);
          }
        }
        // Nothing of a margin is left for the next call.
        for (const Prediction& p : predict_in_place(m, request)) {
          expect_same(p, plain, tolerance);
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
    for (int output = XGB_OUTPUT_CONTRIBS; output <= XGB_OUTPUT_LEAF;
         ++output) {
      EXPECT_NE(predict(m, output, {0, 2}).values, predict(m, output).values);
      for (const Range range : {Range{2, 4}, Range{2, 0}}) {
        expect_refused({[&] { return predict(m, output, range); }},
                       "invalid argument: iteration range (2, " +
                           std::to_string(range.end) +
                           ") does not begin at 0");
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

TEST(XgbBoosterTest, AModelWithoutRoundsPredictsItsBaseScore) {
  for (const std::string booster : {"gbtree", "dart"}) {
    const Model m(Kind{booster, 1, 0, {{"base_score", "0.25"}}});
    // In place, dart returns what this leaves in the booster's buffer.
    const Prediction shifted =
        predict_dmatrix(m, Request{}.with_margin(m.margin));
    EXPECT_EQ(shifted.values, m.margin);
    if (booster == "dart") {
      expect_refused(in_place_calls(m, {}),
                     "invalid argument: a dart booster without rounds cannot "
                     "predict in place");
    } else {
      for (const Prediction& p : predict_in_place(m, {})) {
        EXPECT_EQ(p.values, std::vector<float>(8, 0.25f)) << xgb_last_error();
      }
    }
    EXPECT_EQ(predict(m, XGB_OUTPUT_VALUE).values,
              std::vector<float>(8, 0.25f));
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
    // XGBoost knows the rows of columns.
    EXPECT_EQ(predict_columnar(
                  m, 4, {.margin = floats.data(), .n_margin = 4 * outputs})
                  .rc,
              1);
  }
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
