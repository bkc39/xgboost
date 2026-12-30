#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace xgbcompat_test_support {

using Params = std::vector<std::pair<std::string, std::string>>;

inline std::string params_json(const Params& params) {
  std::string pairs;
  for (const auto& [key, value] : params) {
    pairs += (pairs.empty() ? "[\"" : ",[\"") + key + "\",\"" + value + "\"]";
  }
  return "{\"params\":[" + pairs + "]}";
}

struct Kind {
  std::string booster = "gbtree";
  std::uint64_t outputs = 1;
  int rounds = 2;
  Params params = {};
};

inline const Params kDropTrees = {
    {"rate_drop", "0.5"}, {"one_drop", "1"}, {"seed", "3"}};

struct Range {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

inline const Kind kOneOutput{"gbtree", 1, 4, {}};
inline const Kind kThreeOutputs{"gbtree", 3, 2, {}};
inline const Kind kVectorLeaf{
    "gbtree", 3, 2, {{"multi_strategy", "multi_output_tree"}}};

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
    Params params = {{"booster", kind.booster},
                     {"verbosity", "0"},
                     {"min_child_weight", "0"}};
    if (kind.outputs > 1) {
      params.emplace_back("objective", "multi:softprob");
      params.emplace_back("num_class", std::to_string(kind.outputs));
    }
    params.insert(params.end(), kind.params.begin(), kind.params.end());
    EXPECT_EQ(xgb_booster_set_params(booster, params_json(params).c_str()), 0)
        << xgb_last_error();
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

inline Prediction predict(const Model& m, int output, Range range = {},
                          std::uint64_t capacity = 1000,
                          xgb_dmatrix_t dmat = nullptr) {
  return predicted(capacity, [&](auto... out) {
    return xgb_booster_predict(m.booster, output, range.begin, range.end,
                               dmat ? dmat : m.dtrain, 0, out...);
  });
}

}  // namespace xgbcompat_test_support
