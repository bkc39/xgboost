#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr const char* kConfig = "{\"missing\":NaN,\"max_bin\":8,\"nthread\":2}";

const Params kSmallBins = {
    {"max_bin", "8"}, {"nthread", "2"}, {"verbosity", "0"}, {"eta", "0.3"}};

// Two columns of numbers and one of codes, of which `shift` moves the first.
struct Matrix {
  std::uint64_t nrow = 200;
  std::vector<float> rows;
  std::vector<float> labels;

  explicit Matrix(float shift = 0.0f) {
    for (std::uint64_t i = 0; i < nrow; ++i) {
      const auto number = static_cast<float>(i * 7919 % 1009) / 10.0f;
      const auto code = static_cast<float>(i % 5);
      rows.insert(rows.end(),
                  {number + shift, i % 9 == 4 ? kNaN : -number, code});
      labels.push_back(number + (i % 5 == 2 ? 40.0f : 0.0f) +
                       static_cast<float>(i % 3));
    }
  }

  void describe(xgb_dmatrix_t h, bool categorical) const {
    EXPECT_EQ(
        xgb_dmatrix_set_float_info(h, "label", labels.data(), labels.size()),
        0);
    if (categorical) {
      const char* types[] = {"q", "q", "c"};
      EXPECT_EQ(xgb_dmatrix_set_str_feature_info(h, "feature_type", types, 3),
                0);
    }
  }

  [[nodiscard]] xgb_dmatrix_t plain(bool categorical = false) const {
    xgb_dmatrix_t h = xgb_dmatrix_create_from_mat(rows.data(), nrow, 3, kNaN);
    describe(h, categorical);
    return h;
  }

  [[nodiscard]] xgb_dmatrix_t bins(bool categorical = false) const {
    xgb_dmatrix_t proxy = xgb_proxy_dmatrix_create();
    describe(proxy, categorical);
    xgb_dmatrix_t h = xgb_quantile_dmatrix_create_from_dense(
        proxy, nullptr, rows.data(), nrow, 3, kConfig);
    EXPECT_NE(h, nullptr) << xgb_last_error();
    xgb_dmatrix_free(proxy);
    return h;
  }
};

struct Found {
  int kind;
  std::uint64_t feature;
  float value;
};

Found find(xgb_booster_t booster, xgb_dmatrix_t dmat, Range rounds = {}) {
  Found out{-1, 99, -1.0f};
  EXPECT_EQ(
      xgb_booster_find_split_in_bin(booster, rounds.begin, rounds.end, dmat,
                                    &out.kind, &out.feature, &out.value),
      0)
      << xgb_last_error();
  return out;
}

xgb_booster_t booster_with(Params params) {
  xgb_booster_t booster = xgb_booster_create(nullptr, 0);
  params.insert(params.end(), kSmallBins.begin(), kSmallBins.end());
  EXPECT_EQ(xgb_booster_set_params(booster, params_json(params).c_str()), 0);
  return booster;
}

void train(xgb_booster_t booster, xgb_dmatrix_t dtrain, int rounds) {
  for (int i = 0; i < rounds; ++i) {
    EXPECT_EQ(xgb_booster_update_one_iter(booster, i, dtrain), 0)
        << xgb_last_error();
  }
}

TEST(XgbSplitInBinTest, AModelOfTheSameRowsHasNone) {
  const std::vector<Params> kinds = {
      {},
      {{"booster", "dart"}, {"rate_drop", "0.5"}, {"one_drop", "1"}},
      {{"num_parallel_tree", "3"}, {"subsample", "0.5"}},
      {{"max_depth", "1"}, {"min_split_loss", "1e30"}},
      {{"updater", "grow_quantile_histmaker,prune"}, {"gamma", "2000"}},
  };
  const Matrix m;
  for (const bool categorical : {false, true}) {
    xgb_dmatrix_t plain = m.plain(categorical);
    xgb_dmatrix_t bins = m.bins(categorical);
    for (const auto& params : kinds) {
      xgb_booster_t booster = booster_with(params);
      train(booster, plain, 5);
      EXPECT_EQ(find(booster, bins).kind, XGB_SPLIT_NONE);
      xgb_booster_free(booster);
    }
    xgb_dmatrix_free(plain);
    xgb_dmatrix_free(bins);
  }
}

TEST(XgbSplitInBinTest, ALinearModelHasNone) {
  const Matrix m;
  xgb_dmatrix_t plain = m.plain();
  xgb_dmatrix_t bins = Matrix(0.05f).bins();
  xgb_booster_t booster = booster_with({{"booster", "gblinear"}});
  train(booster, plain, 2);
  EXPECT_EQ(find(booster, bins).kind, XGB_SPLIT_NONE);
  xgb_booster_free(booster);
  xgb_dmatrix_free(plain);
  xgb_dmatrix_free(bins);
}

TEST(XgbSplitInBinTest, FindsASplitOfNumbersInTheRoundsThatHaveOne) {
  const Matrix m;
  const Matrix moved(0.05f);
  xgb_dmatrix_t bins = m.bins();
  xgb_dmatrix_t other = moved.plain();
  xgb_booster_t booster = booster_with({{"num_parallel_tree", "2"}});
  train(booster, bins, 3);
  EXPECT_EQ(find(booster, bins).kind, XGB_SPLIT_NONE);
  train(booster, other, 2);
  for (const Range rounds : {Range{0, 0}, {0, 4}, {3, 4}, {4, 5}, {4, 99}}) {
    const Found found = find(booster, bins, rounds);
    EXPECT_EQ(found.kind, XGB_SPLIT_OF_NUMBERS);
    EXPECT_EQ(found.feature, 0U);
    EXPECT_GT(found.value, 0.0f);
  }
  for (const Range rounds : {Range{0, 3}, {1, 2}, {5, 9}}) {
    EXPECT_EQ(find(booster, bins, rounds).kind, XGB_SPLIT_NONE);
  }
  xgb_booster_free(booster);
  xgb_dmatrix_free(bins);
  xgb_dmatrix_free(other);
}

// A bin of numbers may hold several codes, and a bin of a category only one.
TEST(XgbSplitInBinTest, CodesAreKeptApartOnlyInBinsOfCategories) {
  const Matrix m;
  xgb_dmatrix_t numbers = m.bins(false);
  xgb_dmatrix_t codes = m.bins(true);
  const Params only_codes = {{"max_depth", "4"}};
  xgb_booster_t by_codes = booster_with(only_codes);
  train(by_codes, codes, 3);
  const Found found = find(by_codes, numbers);
  EXPECT_EQ(found.kind, XGB_SPLIT_OF_CATEGORIES);
  EXPECT_EQ(found.feature, 2U);
  xgb_booster_t by_numbers = booster_with(only_codes);
  train(by_numbers, numbers, 3);
  EXPECT_EQ(find(by_numbers, codes).kind, XGB_SPLIT_NONE);
  xgb_booster_free(by_codes);
  xgb_booster_free(by_numbers);
  xgb_dmatrix_free(numbers);
  xgb_dmatrix_free(codes);
}

// It is missing in every row, whatever the split.
TEST(XgbSplitInBinTest, AFeatureThatTheMatrixDoesNotHaveIsRight) {
  Matrix m;
  for (std::uint64_t i = 0; i < m.nrow; ++i) {
    m.labels[i] = m.rows[3 * i + 2];
  }
  xgb_dmatrix_t plain = m.plain();
  const std::vector<float> column(m.nrow, 1.0f);
  xgb_dmatrix_t proxy = xgb_proxy_dmatrix_create();
  xgb_dmatrix_t narrow = xgb_quantile_dmatrix_create_from_dense(
      proxy, nullptr, column.data(), m.nrow, 1, kConfig);
  EXPECT_NE(narrow, nullptr) << xgb_last_error();
  xgb_booster_t booster = booster_with({});
  train(booster, plain, 2);
  EXPECT_EQ(find(booster, narrow).kind, XGB_SPLIT_NONE);
  xgb_booster_free(booster);
  xgb_dmatrix_free(proxy);
  xgb_dmatrix_free(narrow);
  xgb_dmatrix_free(plain);
}

TEST(XgbSplitInBinTest, RefusesNullAndSaysWhatXGBoostSays) {
  const Matrix m;
  xgb_dmatrix_t plain = m.plain();
  xgb_booster_t booster = booster_with({});
  int kind = 0;
  std::uint64_t feature = 0;
  float value = 0.0f;
  EXPECT_EQ(xgb_booster_find_split_in_bin(nullptr, 0, 0, plain, &kind, &feature,
                                          &value),
            1);
  EXPECT_EQ(xgb_booster_find_split_in_bin(booster, 0, 0, plain, nullptr,
                                          &feature, &value),
            1);
  EXPECT_NE(std::string(xgb_last_error()).find("invalid argument"),
            std::string::npos);
  EXPECT_EQ(xgb_booster_find_split_in_bin(booster, 0, 0, plain, &kind, &feature,
                                          &value),
            1);
  xgb_dmatrix_t fresh = m.plain();
  train(booster, plain, 1);
  EXPECT_EQ(xgb_booster_find_split_in_bin(booster, 0, 0, fresh, &kind, &feature,
                                          &value),
            1);
  EXPECT_NE(std::string(xgb_last_error()).find("quantile cut"),
            std::string::npos);
  xgb_booster_free(booster);
  xgb_dmatrix_free(plain);
  xgb_dmatrix_free(fresh);
}

}  // namespace
