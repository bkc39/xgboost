#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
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

// Handles that the test frees.
struct Model {
  xgb_booster_t booster = nullptr;
  xgb_dmatrix_t dtrain = nullptr;
  RegressionFixture fixture = make_regression_fixture();
  std::vector<float> margin;

  explicit Model(std::uint64_t outputs) : margin(fixture.nrow * outputs) {
    for (std::size_t i = 0; i < margin.size(); ++i) {
      margin[i] = 0.25f * static_cast<float>(i * i % 7);
    }
    if (outputs > 1) {
      for (std::size_t i = 0; i < fixture.nrow; ++i) {
        fixture.labels[i] = static_cast<float>(i % outputs);
      }
    }
    dtrain = make_train_matrix(fixture);
    booster = xgb_booster_create(&dtrain, 1);
    if (outputs > 1) {
      xgb_booster_set_param(booster, "objective", "multi:softprob");
      xgb_booster_set_param(booster, "num_class",
                            std::to_string(outputs).c_str());
    }
    xgb_booster_set_param(booster, "min_child_weight", "0");
    for (int i = 0; i < 2; ++i) {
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
};

std::string config(int type, bool strict, const char* rest = "") {
  return "{\"type\":" + std::to_string(type) +
         ",\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,"
         "\"strict_shape\":" +
         (strict ? "true" : "false") + rest + "}";
}

std::string inplace_config(int type) {
  return config(type, false, ",\"missing\":-1.0");
}

struct ShapeCase {
  int type;
  bool strict;
  std::vector<std::uint64_t> shape;
};

TEST(XgbBoosterTest, PredictReportsTheShapeOfEveryType) {
  // Values, margins, two kinds of contributions and of interactions, leaves.
  const std::vector<ShapeCase> one = {
      {0, false, {8}},         {1, false, {8}},        {2, false, {8, 4}},
      {3, false, {8, 4}},      {4, false, {8, 4, 4}},  {5, false, {8, 4, 4}},
      {6, false, {8, 2}},      {0, true, {8, 1}},      {2, true, {8, 1, 4}},
      {4, true, {8, 1, 4, 4}}, {6, true, {8, 2, 1, 1}}};
  const std::vector<ShapeCase> three = {
      {0, false, {8, 3}},       {1, false, {8, 3}},
      {2, false, {8, 3, 4}},    {3, false, {8, 3, 4}},
      {4, false, {8, 3, 4, 4}}, {5, false, {8, 3, 4, 4}},
      {6, false, {8, 6}},       {0, true, {8, 3}},
      {2, true, {8, 3, 4}},     {4, true, {8, 3, 4, 4}},
      {6, true, {8, 2, 3, 1}}};
  for (const auto& [outputs, cases] :
       {std::pair{1, one}, std::pair{3, three}}) {
    const Model m(static_cast<std::uint64_t>(outputs));
    for (const auto& [type, strict, shape] : cases) {
      const std::string json = config(type, strict);
      const auto predict = [&, booster = m.booster,
                            dmat = m.dtrain](auto... out) {
        return xgb_booster_predict(booster, dmat, json.c_str(), out...);
      };
      const Prediction full = predicted(1000, predict);
      EXPECT_EQ(full.rc, 0) << json << xgb_last_error();
      EXPECT_EQ(full.shape, shape) << json;

      const Prediction small = predicted(full.values.size() - 1, predict);
      EXPECT_EQ(small.rc, 2) << json;
      EXPECT_EQ(small.shape, shape) << json;
      for (const float v : small.values) {
        EXPECT_EQ(v, -42.0f) << json;
      }

      const Prediction exact = predicted(full.values.size(), predict);
      EXPECT_EQ(exact.rc, 0) << json;
      EXPECT_EQ(exact.values, full.values) << json;
    }
  }
}

TEST(XgbBoosterTest, PredictRefusesInvalidArguments) {
  const Model m(1);
  std::uint64_t shape[XGB_MAX_PREDICTION_DIM] = {};
  std::uint64_t dim = 0;
  EXPECT_EQ(xgb_booster_predict(m.booster, m.dtrain, kPredictConfig, 0, nullptr,
                                shape, &dim),
            2);
  EXPECT_EQ(dim, 1u);
  EXPECT_EQ(shape[0], 8u);
  EXPECT_EQ(xgb_booster_predict(m.booster, m.dtrain, kPredictConfig, 8, nullptr,
                                shape, &dim),
            1);
  EXPECT_STREQ(xgb_last_error(), "xgb_booster_predict: invalid argument");
  float out[8] = {};
  EXPECT_EQ(xgb_booster_predict(m.booster, m.dtrain, kPredictConfig, 8, out,
                                nullptr, &dim),
            1);
  EXPECT_EQ(xgb_booster_predict(m.booster, m.dtrain, kPredictConfig, 8, out,
                                shape, nullptr),
            1);
  EXPECT_EQ(xgb_booster_predict(m.booster, m.dtrain, "{}", 8, out, shape, &dim),
            1);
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

struct Margin {
  const float* values = nullptr;
  std::uint64_t length = 0;
};

Prediction predict_dense(const Model& m, int type, Margin margin = {},
                         std::uint64_t capacity = 1000) {
  const auto& f = m.fixture;
  const std::string json = inplace_config(type);
  return predicted(capacity, [&](auto... out) {
    return xgb_booster_predict_from_dense(m.booster, f.features.data(), f.nrow,
                                          f.ncol, margin.values, margin.length,
                                          json.c_str(), out...);
  });
}

Prediction predict_csr(const Model& m, const SparseInput& in, int type,
                       Margin margin = {}, std::uint64_t capacity = 1000) {
  const std::string json = inplace_config(type);
  return predicted(capacity, [&](auto... out) {
    return xgb_booster_predict_from_csr(
        m.booster, in.indptr.data(), in.indptr.size(), in.indices.data(),
        in.data.data(), in.data.size(), in.bound, margin.values, margin.length,
        json.c_str(), out...);
  });
}

Prediction predict_columnar(const Model& m, std::uint64_t nrow, int type,
                            Margin margin = {}, std::uint64_t capacity = 1000) {
  const Columns columns(m.fixture);
  const std::string json = inplace_config(type);
  return predicted(capacity, [&](auto... out) {
    return xgb_booster_predict_from_columnar(m.booster, columns.json.c_str(),
                                             nrow, margin.values, margin.length,
                                             json.c_str(), out...);
  });
}

// The DMatrix is the oracle.
Prediction predict_dmatrix(const Model& m, int type, Margin margin = {}) {
  xgb_dmatrix_t h = make_train_matrix(m.fixture);
  if (margin.values) {
    const std::string json =
        array_interface(reinterpret_cast<std::uintptr_t>(margin.values), "<f4",
                        {m.fixture.nrow, margin.length / m.fixture.nrow});
    EXPECT_EQ(
        xgb_dmatrix_set_info_from_interface(h, "base_margin", json.c_str()), 0);
  }
  Prediction out = predicted(1000, [&](auto... rest) {
    return xgb_booster_predict(m.booster, h, config(type, false).c_str(),
                               rest...);
  });
  xgb_dmatrix_free(h);
  return out;
}

void expect_same(const Prediction& actual, const Prediction& expected) {
  EXPECT_EQ(actual.rc, 0) << xgb_last_error();
  EXPECT_EQ(actual.shape, expected.shape);
  EXPECT_EQ(actual.values, expected.values);
}

TEST(XgbBoosterTest, InplacePredictionsMatchDMatrix) {
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model m(outputs);
    const SparseInput csr = all_values(m.fixture);
    const Margin margin{m.margin.data(), m.margin.size()};
    for (const int type : {0, 1}) {
      const Prediction plain = predict_dmatrix(m, type);
      ASSERT_EQ(plain.rc, 0) << xgb_last_error();
      expect_same(predict_dense(m, type), plain);
      expect_same(predict_csr(m, csr, type), plain);
      expect_same(predict_columnar(m, 8, type), plain);

      const Prediction shifted = predict_dmatrix(m, type, margin);
      ASSERT_NE(shifted.values, plain.values);
      expect_same(predict_dense(m, type, margin), shifted);
      expect_same(predict_csr(m, csr, type, margin), shifted);
      expect_same(predict_columnar(m, 8, type, margin), shifted);

      // Nothing of a margin is left for the next call.
      expect_same(predict_dense(m, type), plain);
      expect_same(predict_csr(m, csr, type), plain);
      expect_same(predict_columnar(m, 8, type), plain);
    }
    for (const Prediction& small :
         {predict_dense(m, 0, margin, 7), predict_csr(m, csr, 0, margin, 7),
          predict_columnar(m, 8, 0, margin, 7)}) {
      EXPECT_EQ(small.rc, 2);
      EXPECT_EQ(small.shape, predict_dmatrix(m, 0).shape);
      EXPECT_EQ(small.values, std::vector<float>(7, -42.0f));
    }
  }
}

TEST(XgbBoosterTest, InplacePredictionRefusesABaseMarginOfTheWrongSize) {
  for (const std::uint64_t outputs : {1u, 3u}) {
    const Model m(outputs);
    const SparseInput csr = all_values(m.fixture);
    const Prediction plain = predict_dmatrix(m, 0);
    const std::vector<float> floats(100, 1.0f);
    const auto expect_refused = [&](Margin margin, const std::string& error) {
      for (const auto& predict : std::vector<std::function<Prediction()>>{
               [&] { return predict_dense(m, 0, margin); },
               [&] { return predict_csr(m, csr, 0, margin); },
               [&] { return predict_columnar(m, 8, 0, margin); }}) {
        EXPECT_EQ(predict().rc, 1) << margin.length;
        EXPECT_NE(std::string(xgb_last_error()).find(error), std::string::npos)
            << xgb_last_error();
        expect_same(predict_dense(m, 0), plain);
      }
    };
    for (const std::uint64_t length : {0u, 1u, 7u, 9u, 23u}) {
      expect_refused({floats.data(), length},
                     "invalid argument: base_margin has length " +
                         std::to_string(length) + ", but there are 8 rows");
    }
    expect_refused({nullptr, 8 * outputs},
                   "invalid argument: base_margin is null");
    expect_refused({floats.data(), 16}, "Invalid shape of base_margin");
    expect_refused({floats.data(), outputs == 1 ? 24u : 8u},
                   "Invalid shape of base_margin");
    // XGBoost knows the rows of columns.
    EXPECT_EQ(predict_columnar(m, 4, 0, {floats.data(), 4 * outputs}).rc, 1);
  }
}

TEST(XgbBoosterTest, PredictFromDenseRefusesNullAndOverflow) {
  const Model m(1);
  const auto predict = [&](const float* values, std::uint64_t nrow,
                           std::uint64_t ncol) {
    return predicted(8, [&](auto... out) {
      return xgb_booster_predict_from_dense(m.booster, values, nrow, ncol,
                                            nullptr, 0, kInplacePredictConfig,
                                            out...);
    });
  };
  EXPECT_EQ(predict(nullptr, 8, 3).rc, 1);
  EXPECT_STREQ(xgb_last_error(), "invalid argument: values is null");
  const float one = 1.0f;
  EXPECT_EQ(predict(&one, std::uint64_t{1} << 63, 2).rc, 1);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: the size of values overflows");
  const Prediction none = predict(nullptr, 0, 3);
  EXPECT_EQ(none.rc, 0) << xgb_last_error();
  EXPECT_TRUE(none.values.empty());
  EXPECT_EQ(none.shape.at(0), 0u);
}

TEST(XgbBoosterTest, PredictFromCSRRefusesMalformedInput) {
  const Model m(1);
  for (const auto& [input, error] : bad_sparse_inputs("ncol")) {
    EXPECT_EQ(predict_csr(m, input, 0).rc, 1) << error;
    EXPECT_EQ(xgb_last_error(), "invalid argument: " + error);
  }
  // Its low 32 bits are the model's 3 features.
  EXPECT_EQ(
      predict_csr(m, {{0, 1}, {3}, {1.0f}, (std::uint64_t{1} << 32) + 3}, 0).rc,
      1);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: indices[0] is 3, but ncol is 3");

  const auto shape_of = [&](const SparseInput& in) {
    const Prediction p = predict_csr(m, in, 0);
    EXPECT_EQ(p.rc, 0) << xgb_last_error();
    return p.shape;
  };
  using Shape = std::vector<std::uint64_t>;
  EXPECT_EQ(shape_of({{0, 0, 1, 1}, {2}, {1.0f}, 3}), Shape{3});
  EXPECT_EQ(shape_of({{0, 0, 0}, {}, {}, 3}), Shape{2});
  EXPECT_EQ(shape_of({{0}, {}, {}, 3}).at(0), 0u);
}

}  // namespace
