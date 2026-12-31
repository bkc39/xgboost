#include <dlfcn.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

// Trains one round with a parameter XGBoost does not recognise; with
// validate_parameters on, it logs a "Parameters: { ... } are not used"
// warning on this thread.
void train_with_unused_parameter() {
  const auto f = make_regression_fixture();
  xgb_dmatrix_t dtrain = make_train_matrix(f);
  ASSERT_NE(dtrain, nullptr);
  const xgb_dmatrix_t cache[] = {dtrain};
  xgb_booster_t b = xgb_booster_create(cache, 1);
  ASSERT_NE(b, nullptr) << "last error: " << xgb_last_error();
  ASSERT_EQ(xgb_booster_set_param(b, "verbosity", "1"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "validate_parameters", "1"), 0);
  ASSERT_EQ(xgb_booster_set_param(b, "xgbcompat_unused", "1"), 0);
  ASSERT_EQ(xgb_booster_update_one_iter(b, 0, dtrain), 0)
      << "last error: " << xgb_last_error();
  xgb_booster_free(b);
  xgb_dmatrix_free(dtrain);
}

std::vector<std::string> drain_lines() {
  std::uint64_t len = 0;
  std::uint64_t count = 0;
  if (xgb_log_drain(0, nullptr, &len, &count) == 0) {
    return {};
  }
  std::string buf(len, '\0');
  EXPECT_EQ(xgb_log_drain(buf.size(), buf.data(), &len, &count), 0);
  std::vector<std::string> lines;
  std::size_t start = 0;
  for (std::uint64_t i = 0; i < count; ++i) {
    const std::size_t end = buf.find('\0', start);
    lines.push_back(buf.substr(start, end - start));
    start = end + 1;
  }
  return lines;
}

bool mentions_unused(const std::vector<std::string>& lines) {
  for (const std::string& line : lines) {
    if (line.find("xgbcompat_unused") != std::string::npos) {
      return true;
    }
  }
  return false;
}

TEST(XgbLogTest, CaptureQueuesLinesUntilDrained) {
  ASSERT_EQ(xgb_log_capture_begin(), 0) << "last error: " << xgb_last_error();
  train_with_unused_parameter();

  std::uint64_t len = 0;
  std::uint64_t count = 0;
  ASSERT_EQ(xgb_log_drain(0, nullptr, &len, &count), 2);
  EXPECT_GT(len, 0u);
  EXPECT_GT(count, 0u);

  EXPECT_TRUE(mentions_unused(drain_lines()));
  EXPECT_TRUE(drain_lines().empty());
  ASSERT_EQ(xgb_log_capture_end(), 0);
}

TEST(XgbLogTest, CaptureEndRestoresDefaultSinkAndDropsQueue) {
  ASSERT_EQ(xgb_log_capture_begin(), 0);
  train_with_unused_parameter();
  ASSERT_EQ(xgb_log_capture_end(), 0);
  train_with_unused_parameter();

  std::uint64_t len = 1;
  std::uint64_t count = 1;
  EXPECT_EQ(xgb_log_drain(0, nullptr, &len, &count), 0);
  EXPECT_EQ(len, 0u);
  EXPECT_EQ(count, 0u);
}

TEST(XgbLogTest, EachCapturedThreadHasItsOwnQueue) {
  ASSERT_EQ(xgb_log_capture_begin(), 0);
  std::vector<std::string> own;
  std::thread([&own] {
    ASSERT_EQ(xgb_log_capture_thread(), 0);
    train_with_unused_parameter();
    own = drain_lines();
  }).join();
  EXPECT_TRUE(mentions_unused(own));
  EXPECT_TRUE(drain_lines().empty());
  ASSERT_EQ(xgb_log_capture_end(), 0);
}

TEST(XgbLogTest, CaptureEndDropsTheQueuesOfOtherThreads) {
  ASSERT_EQ(xgb_log_capture_begin(), 0);
  std::vector<std::string> left;
  std::thread([&left] {
    ASSERT_EQ(xgb_log_capture_thread(), 0);
    train_with_unused_parameter();
    std::thread([] { ASSERT_EQ(xgb_log_capture_end(), 0); }).join();
    left = drain_lines();
  }).join();
  EXPECT_TRUE(left.empty());
}

TEST(XgbLogTest, NoThreadIsCapturedWithoutACapture) {
  ASSERT_EQ(xgb_log_capture_thread(), 0);
  train_with_unused_parameter();
  EXPECT_TRUE(drain_lines().empty());
}

TEST(XgbLogTest, ForeignLogCallbackRegistrationIsNotExported) {
  EXPECT_NE(dlsym(RTLD_DEFAULT, "xgb_log_drain"), nullptr);
  EXPECT_EQ(dlsym(RTLD_DEFAULT, "xgb_register_log_callback"), nullptr);
}

TEST(XgbLogTest, DrainRejectsNullOutputs) {
  std::uint64_t len = 0;
  EXPECT_EQ(xgb_log_drain(0, nullptr, &len, nullptr), 1);
  EXPECT_FALSE(std::string(xgb_last_error()).empty());
}

}  // namespace
