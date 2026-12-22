#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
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

TEST(XgbDMatrixTest, CreateFromCSRArrayInterfaces) {
  std::vector<std::uint64_t> indptr = {0, 2, 4};
  std::vector<std::uint32_t> indices = {0, 2, 1, 2};
  std::vector<float> data = {1.0f, 3.0f, 5.0f, 6.0f};
  const std::string indptr_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(indptr.data()), "<u8", {3});
  const std::string indices_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(indices.data()), "<u4", {4});
  const std::string data_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(data.data()), "<f4", {4});
  xgb_dmatrix_t h =
      xgb_dmatrix_create_from_csr(indptr_ai.c_str(), indices_ai.c_str(),
                                  data_ai.c_str(), 3, "{\"missing\":-1.0}");
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 3u);
  xgb_dmatrix_free(h);
}

TEST(XgbDMatrixTest, CreateFromCSCArrayInterfaces) {
  std::vector<std::uint64_t> indptr = {0, 1, 2, 4};
  std::vector<std::uint32_t> indices = {0, 1, 0, 1};
  std::vector<float> data = {1.0f, 5.0f, 3.0f, 6.0f};
  const std::string indptr_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(indptr.data()), "<u8", {4});
  const std::string indices_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(indices.data()), "<u4", {4});
  const std::string data_ai = array_interface(
      reinterpret_cast<std::uintptr_t>(data.data()), "<f4", {4});
  xgb_dmatrix_t h =
      xgb_dmatrix_create_from_csc(indptr_ai.c_str(), indices_ai.c_str(),
                                  data_ai.c_str(), 2, "{\"missing\":-1.0}");
  ASSERT_NE(h, nullptr) << "last error: " << xgb_last_error();
  std::uint64_t nrow = 0;
  std::uint64_t ncol = 0;
  EXPECT_EQ(xgb_dmatrix_num_row(h, &nrow), 0);
  EXPECT_EQ(xgb_dmatrix_num_col(h, &ncol), 0);
  EXPECT_EQ(nrow, 2u);
  EXPECT_EQ(ncol, 3u);
  xgb_dmatrix_free(h);
}

using CreateSparse = xgb_dmatrix_t (*)(const char*, const char*, const char*,
                                       std::uint64_t, const char*);

xgb_dmatrix_t create(CreateSparse f, const SparseInput& in) {
  return f(array_interface(in.indptr, "<u8").c_str(),
           array_interface(in.indices, "<u4").c_str(),
           array_interface(in.data, "<f4").c_str(), in.bound,
           "{\"missing\":-1.0}");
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

template <typename T>
void expect_checked(const std::string& typestr) {
  const std::vector<T> indptr = {0, 2};
  const std::vector<T> good = {0, 1};
  const std::vector<T> bad = {0, 100};
  const std::vector<float> values = {1.0f, 2.0f};
  const std::string data = array_interface(values, "<f4");
  const auto create_with = [&](const std::vector<T>& indices) {
    return xgb_dmatrix_create_from_csr(
        array_interface(indptr, typestr).c_str(),
        array_interface(indices, typestr).c_str(), data.c_str(), 2,
        "{\"missing\":-1.0}");
  };
  xgb_dmatrix_t h = create_with(good);
  EXPECT_NE(h, nullptr) << typestr << ": " << xgb_last_error();
  xgb_dmatrix_free(h);
  EXPECT_EQ(create_with(bad), nullptr) << typestr;
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: indices[1] is 100, but ncol is 2")
      << typestr;
}

TEST(XgbDMatrixTest, SparseCheckReadsEveryIntegerType) {
  expect_checked<std::int8_t>("|i1");
  expect_checked<std::int16_t>("<i2");
  expect_checked<std::int32_t>("<i4");
  expect_checked<std::int64_t>("<i8");
  expect_checked<std::uint8_t>("|u1");
  expect_checked<std::uint16_t>("<u2");
  expect_checked<std::uint32_t>("<u4");
  expect_checked<std::uint64_t>("<u8");
}

TEST(XgbDMatrixTest, SparseCheckReadsJson) {
  const std::vector<std::uint64_t> offsets = {0, 2};
  const std::vector<float> values = {1.0f, 2.0f};
  const std::string address =
      std::to_string(reinterpret_cast<std::uintptr_t>(offsets.data()));
  const std::string indices = array_interface(offsets, "<u8");
  const std::string data = array_interface(values, "<f4");
  const auto create_with = [&](const std::string& indptr) {
    return xgb_dmatrix_create_from_csr(indptr.c_str(), indices.c_str(),
                                       data.c_str(), 3, "{\"missing\":-1.0}");
  };
  // As NumPy describes an array.
  xgb_dmatrix_t h = create_with(
      "{ \"descr\": [[\"\", \"<u8\"]], \"strides\": null, \"data\": [" +
      address +
      ", true],\n \"typestr\": \"<u8\", \"shape\": [2], \"version\": 3 }");
  EXPECT_NE(h, nullptr) << xgb_last_error();
  xgb_dmatrix_free(h);

  const std::string start = "{\"version\":3,\"data\":[" + address + ",false],";
  h = create_with(start + "\"typestr\":\"<u8\",\"shape\":[2],\"strides\":[8]}");
  EXPECT_NE(h, nullptr) << xgb_last_error();
  xgb_dmatrix_free(h);

  for (const std::string& malformed : {
           std::string(),
           std::string("{}"),
           std::string("[]"),
           std::string("{\"data\":"),
           start,
           start + "\"typestr\":\"<u8\"}",
           start + "\"shape\":[2]}",
           start + "\"typestr\":\"<u8\",\"shape\":[1,2]}",
           start + "\"typestr\":\"<u8\",\"shape\":[-2]}",
           start + "\"typestr\":\">u8\",\"shape\":[2]}",
           start + "\"typestr\":\"<u8\",\"shape\":[2],\"strides\":[16]}",
           start + "\"typestr\":\"<u8\",\"shape\":[2],\"strides\":[0]}",
           std::string("{\"version\":3,\"data\":[0,false],"
                       "\"typestr\":\"<u8\",\"shape\":[2]}"),
       }) {
    EXPECT_EQ(create_with(malformed), nullptr) << malformed;
    EXPECT_STREQ(xgb_last_error(),
                 "invalid argument: indptr is not the array interface of a "
                 "contiguous one-dimensional array")
        << malformed;
  }
  EXPECT_EQ(create_with(data), nullptr);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: indptr does not hold integers");
}

TEST(XgbDMatrixTest, SparseCheckRefusesStridesOfSixteenByteValues) {
  const std::vector<std::uint64_t> offsets = {0, 2};
  const std::string integers = array_interface(offsets, "<u8");
  alignas(16) const unsigned char values[32] = {};
  const std::string data =
      "{\"version\":3,\"typestr\":\"<f16\",\"shape\":[2],\"data\":[" +
      std::to_string(reinterpret_cast<std::uintptr_t>(values)) + ",true]";
  EXPECT_EQ(xgb_dmatrix_create_from_csr(integers.c_str(), integers.c_str(),
                                        (data + ",\"strides\":[16]}").c_str(),
                                        3, "{\"missing\":-1.0}"),
            nullptr);
  EXPECT_STREQ(xgb_last_error(),
               "invalid argument: data is not the array interface of a "
               "contiguous one-dimensional array");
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
