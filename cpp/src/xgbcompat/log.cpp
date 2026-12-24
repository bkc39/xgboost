#include <xgboost/c_api.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <string>

#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace xgbcompat {
namespace {

std::mutex g_log_mutex;
std::deque<std::string> g_log_queue;
std::atomic<bool> g_log_capturing{false};

// XGBoost's default sink, used whenever capture is off.
void log_sink(const char* msg) {
  const char* text = msg ? msg : "";
  if (!g_log_capturing.load()) {
    std::cerr << text << '\n';
    return;
  }
  std::lock_guard<std::mutex> lock(g_log_mutex);
  g_log_queue.emplace_back(text);
}

}  // namespace
}  // namespace xgbcompat

extern "C" {

int xgb_log_capture_begin(void) {
  try {
    xgbcompat::check(XGBRegisterLogCallback(xgbcompat::log_sink),
                     "XGBRegisterLogCallback");
    xgbcompat::g_log_capturing.store(true);
    return 0;
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    xgbcompat::g_last_error = "xgb_log_capture_begin: unknown exception";
    return 1;
  }
}

int xgb_log_capture_end(void) {
  try {
    xgbcompat::g_log_capturing.store(false);
    std::lock_guard<std::mutex> lock(xgbcompat::g_log_mutex);
    xgbcompat::g_log_queue.clear();
    return 0;
  } catch (...) {
    xgbcompat::g_last_error = "xgb_log_capture_end: unknown exception";
    return 1;
  }
}

int xgb_log_drain(uint64_t buffer_capacity, char* out_buffer, uint64_t* out_len,
                  uint64_t* out_count) {
  if (!out_len || !out_count || (!out_buffer && buffer_capacity > 0)) {
    xgbcompat::g_last_error = "xgb_log_drain: invalid argument";
    return 1;
  }
  try {
    std::lock_guard<std::mutex> lock(xgbcompat::g_log_mutex);
    uint64_t need = 0;
    for (const std::string& line : xgbcompat::g_log_queue) {
      need += static_cast<uint64_t>(line.size()) + 1;
    }
    *out_len = need;
    *out_count = static_cast<uint64_t>(xgbcompat::g_log_queue.size());
    if (need > buffer_capacity) {
      return 2;
    }
    char* cursor = out_buffer;
    for (const std::string& line : xgbcompat::g_log_queue) {
      cursor = std::copy(line.begin(), line.end(), cursor);
      *cursor++ = '\0';
    }
    xgbcompat::g_log_queue.clear();
    return 0;
  } catch (...) {
    xgbcompat::g_last_error = "xgb_log_drain: unknown exception";
    return 1;
  }
}

}  // extern "C"
