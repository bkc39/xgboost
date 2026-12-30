#include "xgbcompat/detail/batch_source.hpp"

#include <gtest/gtest.h>
#include <xgboost/c_api.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

// Batches of 2 rows with 1 column.  Throws in call `failing` of `next`, or of
// `reset` when `in_reset`.
class Batches final : public xgbcompat::BatchSource {
 public:
  Batches(int count, int failing, bool in_reset)
      : count_(count), failing_(failing), in_reset_(in_reset) {}

  void reset() override {
    given_ = 0;
    if (in_reset_) {
      count_call();
    }
  }

  bool next(DMatrixHandle proxy) override {
    if (!in_reset_) {
      count_call();
    }
    if (given_ == count_) {
      return false;
    }
    rows_ = {static_cast<float>(given_), static_cast<float>(-given_)};
    ++given_;
    const std::string rows =
        "{\"version\":3,\"typestr\":\"<f4\",\"shape\":[2,1],\"data\":[" +
        std::to_string(reinterpret_cast<std::uintptr_t>(rows_.data())) +
        ",true]}";
    xgbcompat::check(XGProxyDMatrixSetDataDense(proxy, rows.c_str()),
                     "XGProxyDMatrixSetDataDense");
    return true;
  }

  [[nodiscard]] int calls() const {
    return calls_;
  }

 private:
  void count_call() {
    if (++calls_ == failing_) {
      throw std::domain_error("call " + std::to_string(calls_) + " failed");
    }
  }

  std::vector<float> rows_;
  int count_;
  int failing_;
  bool in_reset_;
  int given_ = 0;
  int calls_ = 0;
};

DMatrixHandle create(Batches& batches, DMatrixHandle proxy) {
  return xgbcompat::create_quantile_dmatrix(
      batches, proxy, nullptr, R"({"missing":NaN,"max_bin":4,"nthread":2})");
}

TEST(BatchSourceTest, AnErrorInAnyCallIsReportedItself) {
  const xgb_dmatrix_t proxy = xgb_proxy_dmatrix_create();
  for (const bool in_reset : {false, true}) {
    Batches sound(3, 0, in_reset);
    xgb_dmatrix_free(create(sound, proxy));
    ASSERT_GT(sound.calls(), 3);
    for (int failing = 1; failing <= sound.calls(); ++failing) {
      Batches batches(3, failing, in_reset);
      // An error in the last reset would come after the matrix is made.
      try {
        create(batches, proxy);
        ADD_FAILURE() << "call " << failing << " did not fail";
      } catch (const std::domain_error& error) {
        EXPECT_EQ(error.what(), "call " + std::to_string(failing) + " failed");
      }
    }
  }
  xgb_dmatrix_free(proxy);
}

TEST(BatchSourceTest, AnErrorOfXGBoostIsReported) {
  const xgb_dmatrix_t proxy = xgb_proxy_dmatrix_create();
  Batches none(0, 0, false);
  EXPECT_THROW(create(none, proxy), std::runtime_error);
  EXPECT_NE(std::string(xgb_last_error()).find("at least 1 batch"),
            std::string::npos);
  xgb_dmatrix_free(proxy);
}

}  // namespace
