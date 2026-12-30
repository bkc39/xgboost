#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

TEST(XgbDMatrixTest, CreateFreeRoundTrip) {
  const std::vector<float> data = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
  };
  xgb_dmatrix_t h = xgb_dmatrix_create_from_mat(data.data(), 4, 3, -1.0f);
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  xgb_dmatrix_free(h);
}

TEST(XgbDMatrixTest, CreateFromNullDataReturnsNull) {
  xgb_dmatrix_t h = xgb_dmatrix_create_from_mat(nullptr, 4, 3, -1.0f);
  EXPECT_EQ(h, nullptr);
  EXPECT_FALSE(std::string(xgb_last_error()).empty());
}

TEST(XgbDMatrixTest, CreateFromDenseArrayInterface) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::string ai = array_interface(
      reinterpret_cast<std::uintptr_t>(data.data()), "<f4", {2, 3});
  xgb_dmatrix_t h =
      xgb_dmatrix_create_from_dense(ai.c_str(), "{\"missing\":-1.0}");
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 3u);
  xgb_dmatrix_free(h);
}

TEST(XgbDMatrixTest, CreateFromCSR) {
  std::vector<std::uint64_t> indptr = {0, 2, 4};
  std::vector<std::uint32_t> indices = {0, 2, 1, 2};
  std::vector<float> data = {1.0f, 3.0f, 5.0f, 6.0f};
  xgb_dmatrix_t h = xgb_dmatrix_create_from_csr(
      indptr.data(), indptr.size(), indices.data(), data.data(), data.size(), 3,
      "{\"missing\":-1.0}");
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 3u);
  xgb_dmatrix_free(h);
}

TEST(XgbDMatrixTest, CreateFromCSC) {
  std::vector<std::uint64_t> indptr = {0, 1, 2, 4};
  std::vector<std::uint32_t> indices = {0, 1, 0, 1};
  std::vector<float> data = {1.0f, 5.0f, 3.0f, 6.0f};
  xgb_dmatrix_t h = xgb_dmatrix_create_from_csc(
      indptr.data(), indptr.size(), indices.data(), data.data(), data.size(), 2,
      "{\"missing\":-1.0}");
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 3u);
  xgb_dmatrix_free(h);
}

using CreateSparse = decltype(&xgb_dmatrix_create_from_csr);

xgb_dmatrix_t create(CreateSparse f, const SparseInput& in) {
  return f(in.indptr.data(), in.indptr.size(), in.indices.data(),
           in.data.data(), in.data.size(), in.bound, "{\"missing\":-1.0}");
}

TEST(XgbDMatrixTest, SparseConstructorsRefuseMalformedInput) {
  for (const auto& [f, bound_name] : {std::pair<CreateSparse, const char*>{
                                          xgb_dmatrix_create_from_csr, "ncol"},
                                      {xgb_dmatrix_create_from_csc, "nrow"}}) {
    for (const auto& [input, error] : bad_sparse_inputs(bound_name)) {
      EXPECT_EQ(create(f, input), nullptr) << error;
      EXPECT_EQ(xgb_last_error(), "invalid argument: " + error);
    }
  }
}

struct LegalSparseInput {
  CreateSparse f;
  SparseInput input;
  std::uint64_t nrow;
  std::uint64_t ncol;
};

TEST(XgbDMatrixTest, SparseConstructorsTakeEmptyLinesAndInferredShapes) {
  const auto csr = xgb_dmatrix_create_from_csr;
  const auto csc = xgb_dmatrix_create_from_csc;
  const std::vector<LegalSparseInput> cases = {
      {csr, {{0, 0, 2, 2}, {2, 0}, {1.0f, 2.0f}, 3}, 3, 3},
      {csc, {{0, 0, 2, 2}, {2, 0}, {1.0f, 2.0f}, 4}, 4, 3},
      {csr, {{0}, {}, {}, 3}, 0, 3},
      {csr, {{0, 0}, {}, {}, 0}, 1, 0},
      {csc, {{0}, {}, {}, 3}, 3, 0},
      // The number that XGBoost takes to mean "infer it from the indices".
      {csr, {{0, 2}, {0, 4}, {1.0f, 2.0f}, UINT64_MAX}, 1, 5},
      {csc, {{0, 2}, {0, 4}, {1.0f, 2.0f}, UINT64_MAX}, 5, 1},
      {csc, {{0, 2}, {0, 4}, {1.0f, 2.0f}, 0}, 5, 1},
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    xgb_dmatrix_t h = create(cases[i].f, cases[i].input);
    ASSERT_NE(h, nullptr) << "case " << i << ": " << xgb_last_error();
    std::uint64_t nrow = 99;
    std::uint64_t ncol = 99;
    EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
    EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
    EXPECT_EQ(nrow, cases[i].nrow) << "case " << i;
    EXPECT_EQ(ncol, cases[i].ncol) << "case " << i;
    xgb_dmatrix_free(h);
  }
}

TEST(XgbDMatrixTest, SparseConstructorsRefuseANullConfig) {
  const std::vector<std::uint64_t> indptr = {0, 1};
  const std::uint32_t index = 0;
  const float value = 1.0f;
  for (const CreateSparse f :
       {xgb_dmatrix_create_from_csr, xgb_dmatrix_create_from_csc}) {
    EXPECT_EQ(f(indptr.data(), 2, &index, &value, 1, 1, nullptr), nullptr);
    EXPECT_STREQ(xgb_last_error(), "invalid argument: config is null");
  }
}

TEST(XgbDMatrixTest, SparseConstructorsRefuseNullArrays) {
  const std::vector<std::uint64_t> indptr = {0, 1};
  const std::vector<std::uint32_t> indices = {0};
  const std::vector<float> values = {1.0f};
  const auto error_with = [&](const std::uint64_t* p, const std::uint32_t* i,
                              const float* v, std::uint64_t nnz) {
    EXPECT_EQ(xgb_dmatrix_create_from_csr(p, 2, i, v, nnz, 3, "{}"), nullptr);
    return std::string(xgb_last_error());
  };
  EXPECT_EQ(error_with(nullptr, indices.data(), values.data(), 1),
            "invalid argument: indptr is null");
  EXPECT_EQ(error_with(indptr.data(), nullptr, values.data(), 1),
            "invalid argument: indices is null");
  EXPECT_EQ(error_with(indptr.data(), indices.data(), nullptr, 1),
            "invalid argument: data is null");
  EXPECT_EQ(error_with(indptr.data(), indices.data(), values.data(),
                       (std::uint64_t{1} << 62) + 1),
            "invalid argument: the size of indices overflows");
}

TEST(XgbDMatrixTest, CreateFromColumnarArrayInterfaces) {
  std::vector<float> col0 = {1.0f, 4.0f};
  std::vector<float> col1 = {2.0f, 5.0f};
  std::vector<float> col2 = {3.0f, 6.0f};
  const std::string col0_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(col0.data()), "<f4", {2});
  const std::string col1_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(col1.data()), "<f4", {2});
  const std::string col2_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(col2.data()), "<f4", {2});
  const std::string data = "[" + col0_ai + "," + col1_ai + "," + col2_ai + "]";
  xgb_dmatrix_t h =
      xgb_dmatrix_create_from_columnar(data.c_str(), "{\"missing\":-1.0}");
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 3u);
  xgb_dmatrix_free(h);
}

struct Contents {
  std::uint64_t nrow = 99;
  std::uint64_t ncol = 99;
  std::vector<std::uint64_t> indptr;
  std::vector<std::uint32_t> indices;
  std::vector<float> values;
  bool operator==(const Contents&) const = default;
};

// Frees `h`.
Contents contents(xgb_dmatrix_t h) {
  Contents c;
  EXPECT_NE(h, nullptr) << xgb_last_error();
  std::uint64_t n = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &c.nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &c.ncol), 0);
  EXPECT_EQ(xgb_dmatrix_num_non_missing(h, &n), 0);
  c.indptr.resize(c.nrow + 1);
  // XGBoost refuses the NULL of an empty vector.
  c.indices.reserve(n + 1);
  c.values.reserve(n + 1);
  c.indices.resize(n);
  c.values.resize(n);
  EXPECT_EQ(xgb_dmatrix_get_data_as_csr(h, "{}", c.indptr.data(),
                                        c.indices.data(), c.values.data()),
            0);
  xgb_dmatrix_free(h);
  return c;
}

xgb_dmatrix_t create_from_columns(const std::vector<const float*>& columns,
                                  std::uint64_t nrow) {
  return xgb_dmatrix_create_from_columns(columns.data(), columns.size(), nrow,
                                         "{\"missing\":-1.0}");
}

TEST(XgbDMatrixTest, CreateFromColumnsMatchesTheRows) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> a = {1.0f, -1.0f, 3.0f, 4.0f};
  const std::vector<float> b = {5.0f, 6.0f, nan, 8.0f};
  const std::vector<float> rows = {1.0f, 5.0f, 1.0f, -1.0f, 6.0f, -1.0f,
                                   3.0f, nan,  3.0f, 4.0f,  8.0f, 4.0f};
  // The first column serves twice.
  const std::vector<const float*> columns = {a.data(), b.data(), a.data()};
  for (const std::uint64_t nrow : {4u, 3u, 1u}) {
    const Contents c = contents(create_from_columns(columns, nrow));
    EXPECT_EQ(c.nrow, nrow);
    EXPECT_EQ(c.ncol, 3u);
    EXPECT_EQ(
        c, contents(xgb_dmatrix_create_from_mat(rows.data(), nrow, 3, -1.0f)));
  }
}

TEST(XgbDMatrixTest, CreateFromColumnsTakesColumnsWithoutRows) {
  const float one = 1.0f;
  for (const float* const column : {&one, static_cast<const float*>(nullptr)}) {
    const Contents c = contents(create_from_columns({column, column}, 0));
    EXPECT_EQ(c.nrow, 0u);
    EXPECT_EQ(c.ncol, 2u);
  }
}

TEST(XgbDMatrixTest, CreateFromColumnsRefusesNullAndOverflow) {
  const float one = 1.0f;
  const auto expect_error = [](xgb_dmatrix_t h, const std::string& error) {
    EXPECT_EQ(h, nullptr);
    EXPECT_EQ(xgb_last_error(), error);
  };
  expect_error(create_from_columns({&one, nullptr}, 1),
               "invalid argument: columns[1] is null");
  expect_error(create_from_columns({}, 1),
               "invalid argument: there are no columns");
  expect_error(create_from_columns({&one}, (std::uint64_t{1} << 62) + 1),
               "invalid argument: the size of columns[0] overflows");
  expect_error(xgb_dmatrix_create_from_columns(nullptr, 1, 1, "{}"),
               "invalid argument: columns is null");
  const float* const column = &one;
  expect_error(xgb_dmatrix_create_from_columns(&column, 1, 1, nullptr),
               "invalid argument: config is null");
}

TEST(XgbDMatrixTest, CreateFromUriLibsvm) {
  const std::string path = "xgbcompat-libsvm-test.txt";
  {
    std::ofstream out(path);
    out << "0 1:1 3:3\n";
    out << "1 2:5 3:6\n";
  }
  const std::string config =
      "{\"uri\":\"" + path + "?format=libsvm\",\"silent\":1}";
  xgb_dmatrix_t h = xgb_dmatrix_create_from_uri(config.c_str());
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 4u);
  xgb_dmatrix_free(h);
  std::remove(path.c_str());
}

TEST(XgbDMatrixTest, SliceRejectsOutOfRangeRows) {
  const std::vector<float> data = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
  };
  xgb_dmatrix_t h = xgb_dmatrix_create_from_mat(data.data(), 3, 2, -1.0f);
  ASSERT_NE(h, nullptr);
  for (const std::int32_t bad : {-1, 3, 1 << 30}) {
    const std::vector<std::int32_t> idx = {0, bad};
    EXPECT_EQ(xgb_dmatrix_slice(h, idx.data(), idx.size(), 0), nullptr)
        << "index " << bad;
    EXPECT_NE(std::string(xgb_last_error()).find("out of range"),
              std::string::npos)
        << "last error: " << xgb_last_error();
  }
  xgb_dmatrix_free(h);
}

TEST(XgbDMatrixTest, SliceRows) {
  const std::vector<float> data = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
  };
  xgb_dmatrix_t h = xgb_dmatrix_create_from_mat(data.data(), 3, 2, -1.0f);
  ASSERT_NE(h, nullptr);
  const std::vector<std::int32_t> idx = {2, 0};
  xgb_dmatrix_t sliced = xgb_dmatrix_slice(h, idx.data(), idx.size(), 0);
  ASSERT_NE(sliced, nullptr) << "last error: " << xgb_last_error();

  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  ASSERT_EQ(xgb_dmatrix_num_row(sliced, &nrow), 0);
  ASSERT_EQ(xgb_dmatrix_num_col(sliced, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 2u);

  std::uint64_t nnz = 0;
  ASSERT_EQ(xgb_dmatrix_num_non_missing(sliced, &nnz), 0);
  std::vector<std::uint64_t> indptr(nrow + 1, 0);
  std::vector<std::uint32_t> indices(nnz, 0);
  std::vector<float> out_data(nnz, 0.0f);
  ASSERT_EQ(xgb_dmatrix_get_data_as_csr(sliced, "{}", indptr.data(),
                                        indices.data(), out_data.data()),
            0);
  ASSERT_EQ(out_data.size(), 4u);
  EXPECT_FLOAT_EQ(out_data[0], 5.0f);
  EXPECT_FLOAT_EQ(out_data[1], 6.0f);
  EXPECT_FLOAT_EQ(out_data[2], 1.0f);
  EXPECT_FLOAT_EQ(out_data[3], 2.0f);

  xgb_dmatrix_free(sliced);
  xgb_dmatrix_free(h);
}

}  // namespace
