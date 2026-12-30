#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr const char* kConfig =
    "{\"missing\":NaN,\"max_bin\":16,\"nthread\":2}";

// Rows with missing values, in each of the layouts.
struct Data {
  std::uint64_t nrow;
  std::uint64_t ncol;
  std::vector<float> rows;
  std::vector<float> labels;

  explicit Data(std::uint64_t nrow_, std::uint64_t ncol_, bool dense = false)
      : nrow(nrow_), ncol(ncol_), rows(nrow * ncol), labels(nrow) {
    for (std::uint64_t i = 0; i < rows.size(); ++i) {
      rows[i] = !dense && i % 7 == 3
                    ? kNaN
                    : static_cast<float>(i * 7919 % 1009) / 10.0f;
    }
    for (std::uint64_t i = 0; i < nrow; ++i) {
      labels[i] = static_cast<float>(i * 31 % 17);
    }
  }

  [[nodiscard]] SparseInput csr() const {
    SparseInput out{{0}, {}, {}, ncol};
    for (std::uint64_t i = 0; i < nrow; ++i) {
      for (std::uint64_t j = 0; j < ncol; ++j) {
        add(out, i, j, static_cast<std::uint32_t>(j));
      }
      out.indptr.push_back(out.indices.size());
    }
    return out;
  }

  [[nodiscard]] SparseInput csc() const {
    SparseInput out{{0}, {}, {}, nrow};
    for (std::uint64_t j = 0; j < ncol; ++j) {
      for (std::uint64_t i = 0; i < nrow; ++i) {
        add(out, i, j, static_cast<std::uint32_t>(i));
      }
      out.indptr.push_back(out.indices.size());
    }
    return out;
  }

  [[nodiscard]] std::vector<std::vector<float>> columns() const {
    std::vector<std::vector<float>> out(ncol, std::vector<float>(nrow));
    for (std::uint64_t i = 0; i < nrow; ++i) {
      for (std::uint64_t j = 0; j < ncol; ++j) {
        out[j][i] = rows[i * ncol + j];
      }
    }
    return out;
  }

 private:
  void add(SparseInput& out, std::uint64_t i, std::uint64_t j,
           std::uint32_t index) const {
    const float value = rows[i * ncol + j];
    if (!std::isnan(value)) {
      out.indices.push_back(index);
      out.data.push_back(value);
    }
  }
};

using Create = std::function<xgb_dmatrix_t(xgb_dmatrix_t proxy)>;
using SetMetadata = std::function<void(xgb_dmatrix_t proxy)>;

xgb_dmatrix_t with_proxy(const SetMetadata& set, const Create& create) {
  xgb_dmatrix_t proxy = xgb_proxy_dmatrix_create();
  EXPECT_NE(proxy, nullptr) << xgb_last_error();
  set(proxy);
  xgb_dmatrix_t out = create(proxy);
  xgb_dmatrix_free(proxy);
  return out;
}

SetMetadata labelled(const std::vector<float>& labels) {
  return [&](xgb_dmatrix_t proxy) {
    EXPECT_EQ(xgb_dmatrix_set_float_info(proxy, "label", labels.data(),
                                         labels.size()),
              0);
  };
}

const SetMetadata kNoMetadata = [](xgb_dmatrix_t) {};

Create from_dense(const Data& d, xgb_dmatrix_t ref = nullptr) {
  return [&d, ref](xgb_dmatrix_t proxy) {
    return xgb_quantile_dmatrix_create_from_dense(proxy, ref, d.rows.data(),
                                                  d.nrow, d.ncol, kConfig);
  };
}

using CreateSparse = decltype(&xgb_quantile_dmatrix_create_from_csr);

Create from_sparse(CreateSparse create, SparseInput input,
                   xgb_dmatrix_t ref = nullptr) {
  return [create, input = std::move(input), ref](xgb_dmatrix_t proxy) {
    return create(proxy, ref, input.indptr.data(), input.indptr.size(),
                  input.indices.data(), input.data.data(), input.data.size(),
                  input.bound, kConfig);
  };
}

Create from_columns(const std::vector<std::vector<float>>& columns,
                    std::uint64_t nrow, xgb_dmatrix_t ref = nullptr) {
  return [&columns, nrow, ref](xgb_dmatrix_t proxy) {
    std::vector<const float*> table;
    table.reserve(columns.size());
    for (const auto& column : columns) {
      table.push_back(column.data());
    }
    return xgb_quantile_dmatrix_create_from_columns(
        proxy, ref, table.data(), table.size(), nrow, kConfig);
  };
}

// The predictions of a model trained on `matrix`, for `scored`.
std::vector<float> trained(xgb_dmatrix_t matrix, xgb_dmatrix_t scored,
                           std::uint64_t n) {
  EXPECT_NE(matrix, nullptr) << xgb_last_error();
  xgb_booster_t booster = xgb_booster_create(&matrix, 1);
  EXPECT_EQ(xgb_booster_set_param(booster, "nthread", "2"), 0);
  EXPECT_EQ(xgb_booster_set_param(booster, "max_bin", "16"), 0);
  for (int round = 0; round < 3; ++round) {
    EXPECT_EQ(xgb_booster_update_one_iter(booster, round, matrix), 0)
        << xgb_last_error();
  }
  auto out = predict_with_dmatrix(booster, scored, n);
  xgb_booster_free(booster);
  return out;
}

TEST(XgbQuantileDMatrixTest, EveryLayoutGivesThePredictionsOfThePlainMatrix) {
  for (const bool dense : {false, true}) {
    const Data d(300, 5, dense);
    xgb_dmatrix_t plain =
        xgb_dmatrix_create_from_mat(d.rows.data(), d.nrow, d.ncol, kNaN);
    labelled(d.labels)(plain);
    const auto expected = trained(plain, plain, d.nrow);
    EXPECT_NE(*std::min_element(expected.begin(), expected.end()),
              *std::max_element(expected.begin(), expected.end()));
    const auto columns = d.columns();
    for (const auto& create :
         {from_dense(d),
          from_sparse(xgb_quantile_dmatrix_create_from_csr, d.csr()),
          from_sparse(xgb_quantile_dmatrix_create_from_csc, d.csc()),
          from_columns(columns, d.nrow)}) {
      xgb_dmatrix_t h = with_proxy(labelled(d.labels), create);
      EXPECT_EQ(trained(h, h, d.nrow), expected);
      EXPECT_EQ(trained(h, plain, d.nrow), expected);
      xgb_dmatrix_free(h);
    }
    xgb_dmatrix_free(plain);
  }
}

// XGBoost takes the position in a full row for the column.
TEST(XgbQuantileDMatrixTest, CsrRowsMayHaveTheirColumnsInAnyOrder) {
  for (const bool dense : {false, true}) {
    const Data d(300, 5, dense);
    const SparseInput sorted = d.csr();
    SparseInput reversed = sorted;
    for (std::uint64_t i = 0; i < d.nrow; ++i) {
      const auto begin = static_cast<std::ptrdiff_t>(sorted.indptr[i]);
      const auto end = static_cast<std::ptrdiff_t>(sorted.indptr[i + 1]);
      std::reverse(reversed.indices.begin() + begin,
                   reversed.indices.begin() + end);
      std::reverse(reversed.data.begin() + begin, reversed.data.begin() + end);
    }
    xgb_dmatrix_t a =
        with_proxy(labelled(d.labels),
                   from_sparse(xgb_quantile_dmatrix_create_from_csr, sorted));
    xgb_dmatrix_t b =
        with_proxy(labelled(d.labels),
                   from_sparse(xgb_quantile_dmatrix_create_from_csr, reversed));
    EXPECT_EQ(trained(b, b, d.nrow), trained(a, a, d.nrow));
    EXPECT_EQ(trained(a, b, d.nrow), trained(a, a, d.nrow));
    xgb_dmatrix_free(a);
    xgb_dmatrix_free(b);
  }
}

void expect_refused(const Create& create, const std::string& problem,
                    const SetMetadata& set = kNoMetadata) {
  EXPECT_EQ(with_proxy(set, create), nullptr) << problem;
  EXPECT_EQ(xgb_last_error(), "invalid argument: " + problem);
}

TEST(XgbQuantileDMatrixTest, RefusesMalformedSparseInput) {
  for (const auto& [input, error] : bad_sparse_inputs("ncol")) {
    expect_refused(from_sparse(xgb_quantile_dmatrix_create_from_csr, input),
                   error);
  }
  for (const auto& [input, error] : bad_sparse_inputs("nrow")) {
    expect_refused(from_sparse(xgb_quantile_dmatrix_create_from_csc, input),
                   error);
  }
  const auto csr = xgb_quantile_dmatrix_create_from_csr;
  const auto csc = xgb_quantile_dmatrix_create_from_csc;
  const std::vector<float> three = {1.0f, 2.0f, 3.0f};
  expect_refused(from_sparse(csr, {{0, 0, 3}, {2, 0, 2}, three, 3}),
                 "row 1 has column 2 twice");
  expect_refused(from_sparse(csr, {{0, 0, 3}, {0, 1, 1}, three, 3}),
                 "row 1 has column 1 twice");
  expect_refused(from_sparse(csc, {{0, 0, 3}, {2, 0, 2}, three, 3}),
                 "row 2 has column 1 twice");
  expect_refused(from_sparse(csr, {{0, 1}, {0}, {1.0f}, UINT64_MAX}),
                 "ncol is 18446744073709551615, but at most 4294967295");
  expect_refused(from_sparse(csc, {{0, 1}, {0}, {1.0f}, UINT64_MAX}),
                 "nrow is 18446744073709551615");
  expect_refused(from_sparse(csc, {{0, 1}, {0}, {1.0f}, 0}),
                 "indices[0] is 0, but nrow is 0");
  expect_refused(from_sparse(csr, {{0, 0}, {}, {}, 0}), "there are no columns");
  expect_refused(from_sparse(csc, {{0}, {}, {}, 3}), "there are no columns");
}

TEST(XgbQuantileDMatrixTest, RefusesNullAndOverflow) {
  const float one = 1.0f;
  const std::uint64_t huge = (std::uint64_t{1} << 62) + 1;
  const std::uint64_t indptr[] = {0, 1};
  const std::uint32_t index = 0;
  const float* const columns[] = {&one, nullptr};
  const auto dense = [&](const float* values, std::uint64_t nrow,
                         std::uint64_t ncol, const char* config) -> Create {
    return [=](xgb_dmatrix_t proxy) {
      return xgb_quantile_dmatrix_create_from_dense(proxy, nullptr, values,
                                                    nrow, ncol, config);
    };
  };
  expect_refused(dense(nullptr, 1, 1, "{}"), "values is null");
  expect_refused(dense(&one, 1, 0, "{}"), "there are no columns");
  expect_refused(dense(&one, huge, 1, "{}"), "the size of values overflows");
  expect_refused(dense(&one, 1, 1, nullptr), "config is null");
  const auto table = [&](const float* const* list, std::uint64_t ncol,
                         std::uint64_t nrow) -> Create {
    return [=](xgb_dmatrix_t proxy) {
      return xgb_quantile_dmatrix_create_from_columns(proxy, nullptr, list,
                                                      ncol, nrow, "{}");
    };
  };
  expect_refused(table(nullptr, 1, 1), "columns is null");
  expect_refused(table(&columns[0], 2, 1), "columns[1] is null");
  expect_refused(table(&columns[0], 0, 1), "there are no columns");
  expect_refused(table(&columns[0], 1, huge),
                 "the size of columns[0] overflows");
  for (const CreateSparse f : {xgb_quantile_dmatrix_create_from_csr,
                               xgb_quantile_dmatrix_create_from_csc}) {
    const auto sparse = [&](const std::uint64_t* p, const std::uint32_t* i,
                            const float* v) -> Create {
      return [=](xgb_dmatrix_t proxy) {
        return f(proxy, nullptr, p, 2, i, v, 1, 1, "{}");
      };
    };
    expect_refused(sparse(nullptr, &index, &one), "indptr is null");
    expect_refused(sparse(&indptr[0], nullptr, &one), "indices is null");
    expect_refused(sparse(&indptr[0], &index, nullptr), "data is null");
  }
  EXPECT_EQ(xgb_quantile_dmatrix_create_from_dense(nullptr, nullptr, &one, 1, 1,
                                                   "{}"),
            nullptr);
  EXPECT_STREQ(xgb_last_error(), "invalid argument: proxy is null");
}

SetMetadata floats(const char* field, std::size_t n) {
  return [=](xgb_dmatrix_t proxy) {
    const std::vector<float> values(n, 1.0f);
    EXPECT_EQ(xgb_dmatrix_set_float_info(proxy, field, values.data(), n), 0);
  };
}

SetMetadata groups(std::vector<std::uint32_t> sizes,
                   const SetMetadata& others = kNoMetadata) {
  return [sizes = std::move(sizes), others](xgb_dmatrix_t proxy) {
    EXPECT_EQ(
        xgb_dmatrix_set_uint_info(proxy, "group", sizes.data(), sizes.size()),
        0);
    others(proxy);
  };
}

TEST(XgbQuantileDMatrixTest, RefusesMetadataThatDoesNotFit) {
  const Data d(20, 5);
  const auto refuses = [&](const SetMetadata& set, const std::string& problem) {
    expect_refused(from_dense(d), problem, set);
  };
  refuses(floats("weight", 19), "weight has length 19, but there are 20 rows");
  refuses(floats("label", 30), "label has length 30, but there are 20 rows");
  refuses(floats("base_margin", 19),
          "base_margin has length 19, but there are 20 rows");
  refuses(floats("label_lower_bound", 1),
          "label_lower_bound has length 1, but there are 20 rows");
  refuses(floats("label_upper_bound", 40),
          "label_upper_bound has length 40, but there are 20 rows");
  refuses(floats("feature_weights", 20),
          "feature_weights has length 20, but there are 5 columns");
  refuses(groups({10, 9}), "the groups have 19 rows, but there are 20 rows");
  refuses(groups({10, 10}, floats("weight", 20)),
          "weight has length 20, but there are 2 groups");
  const Data none(0, 5);
  expect_refused(from_dense(none), "label has length 1, but there are 0 rows",
                 floats("label", 1));
}

TEST(XgbQuantileDMatrixTest, SeveralLabelsForEachRowAreThoseOfThePlainMatrix) {
  const Data d(300, 5);
  std::vector<float> values(d.nrow * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i * 31 % 17);
  }
  for (const char* field : {"label", "base_margin"}) {
    const auto set = [&](xgb_dmatrix_t matrix) {
      EXPECT_EQ(xgb_dmatrix_set_float_info(matrix, field, values.data(),
                                           values.size()),
                0);
      if (std::string(field) == "base_margin") {
        EXPECT_EQ(xgb_dmatrix_set_float_info(matrix, "label", values.data(),
                                             values.size()),
                  0);
      }
    };
    xgb_dmatrix_t plain =
        xgb_dmatrix_create_from_mat(d.rows.data(), d.nrow, d.ncol, kNaN);
    set(plain);
    xgb_dmatrix_t h = with_proxy(set, from_dense(d));
    EXPECT_EQ(trained(h, h, values.size()),
              trained(plain, plain, values.size()));
    xgb_dmatrix_free(h);
    xgb_dmatrix_free(plain);
  }
}

TEST(XgbQuantileDMatrixTest, AMatrixMayHaveNoRows) {
  const Data d(300, 5);
  const Data none(0, 5);
  xgb_dmatrix_t train = with_proxy(labelled(d.labels), from_dense(d));
  const std::vector<std::vector<float>> columns(5);
  for (xgb_dmatrix_t ref : {xgb_dmatrix_t{nullptr}, train}) {
    for (const auto& create :
         {from_dense(none, ref),
          from_sparse(xgb_quantile_dmatrix_create_from_csr, none.csr(), ref),
          from_sparse(xgb_quantile_dmatrix_create_from_csc, none.csc(), ref),
          from_columns(columns, 0, ref)}) {
      xgb_dmatrix_t h = with_proxy(kNoMetadata, create);
      ASSERT_NE(h, nullptr) << xgb_last_error();
      std::uint64_t nrow = 99;
      std::uint64_t ncol = 99;
      EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
      EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
      EXPECT_EQ(nrow, 0u);
      EXPECT_EQ(ncol, 5u);
      xgb_dmatrix_free(h);
    }
  }
  xgb_dmatrix_free(train);
}

std::int64_t peak_memory() {
  rusage usage{};
  EXPECT_EQ(getrusage(RUSAGE_SELF, &usage), 0);
#ifdef __APPLE__
  return usage.ru_maxrss;
#else
  return static_cast<std::int64_t>(usage.ru_maxrss) * 1024;
#endif
}

TEST(XgbQuantileDMatrixTest, RepeatedCallsFreeTheirMemory) {
  const Data d(20000, 10);
  const auto columns = d.columns();
  const SparseInput csc = d.csc();
  SparseInput bad = csc;
  bad.indices[1] = bad.indices[0];
  const auto round = [&] {
    for (const auto& create :
         {from_dense(d), from_columns(columns, d.nrow),
          from_sparse(xgb_quantile_dmatrix_create_from_csc, csc)}) {
      xgb_dmatrix_t h = with_proxy(labelled(d.labels), create);
      ASSERT_NE(h, nullptr) << xgb_last_error();
      xgb_dmatrix_free(h);
    }
    // Refused before XGBoost has the data, then by XGBoost.
    EXPECT_EQ(
        with_proxy(labelled(d.labels),
                   from_sparse(xgb_quantile_dmatrix_create_from_csc, bad)),
        nullptr);
    EXPECT_EQ(with_proxy(labelled(d.labels),
                         [&](xgb_dmatrix_t proxy) {
                           return xgb_quantile_dmatrix_create_from_dense(
                               proxy, nullptr, d.rows.data(), d.nrow, d.ncol,
                               "{\"missing\":[],\"max_bin\":16}");
                         }),
              nullptr);
  };
  for (int i = 0; i < 20; ++i) {
    round();
  }
  const std::int64_t before = peak_memory();
  for (int i = 0; i < 200; ++i) {
    round();
  }
  // The bins of one matrix, a byte for each value.
  EXPECT_LT(peak_memory() - before, static_cast<std::int64_t>(d.nrow * d.ncol));
}

}  // namespace
