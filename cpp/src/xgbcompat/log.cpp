#include <xgboost/c_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <exception>
#include <iostream>
#include <string>

#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace xgbcompat {
namespace {

std::atomic<bool> g_log_capturing{false};
std::atomic<std::uint64_t> g_log_captures{0};

struct LogQueue {
  std::uint64_t capture = 0;
  std::deque<std::string> lines;
};

// The calling thread's lines.  The end of a capture discards those of every
// thread, each at its next use of its queue.
std::deque<std::string>& log_lines() {
  thread_local LogQueue queue;
  const std::uint64_t capture = g_log_captures.load();
  if (queue.capture != capture) {
    queue.lines.clear();
    queue.capture = capture;
  }
  return queue.lines;
}

// XGBoost's default sink, used whenever capture is off.
void log_sink(const char* msg) {
  const char* text = msg ? msg : "";
  if (!g_log_capturing.load()) {
    std::cerr << text << '\n';
    return;
  }
  log_lines().emplace_back(text);
}

void capture_this_thread() {
  check(XGBRegisterLogCallback(log_sink), "XGBRegisterLogCallback");
}

}  // namespace
}  // namespace xgbcompat

extern "C" {

int xgb_log_capture_begin(void) {
  try {
    xgbcompat::capture_this_thread();
    xgbcompat::g_log_capturing.store(true);
    return 0;
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    xgbcompat::g_last_error = "xgb_log_capture_begin: unknown exception";
    return 1;
  }
}

int xgb_log_capture_thread(void) {
  try {
    if (xgbcompat::g_log_capturing.load()) {
      xgbcompat::capture_this_thread();
    }
    return 0;
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    xgbcompat::g_last_error = "xgb_log_capture_thread: unknown exception";
    return 1;
  }
}

int xgb_log_capture_end(void) {
  xgbcompat::g_log_capturing.store(false);
  ++xgbcompat::g_log_captures;
  return 0;
}

int xgb_log_drain(uint64_t buffer_capacity, char* out_buffer, uint64_t* out_len,
                  uint64_t* out_count) {
  if (!out_len || !out_count || (!out_buffer && buffer_capacity > 0)) {
    xgbcompat::g_last_error = "xgb_log_drain: invalid argument";
    return 1;
  }
  try {
    std::deque<std::string>& lines = xgbcompat::log_lines();
    uint64_t need = 0;
    for (const std::string& line : lines) {
      need += static_cast<uint64_t>(line.size()) + 1;
    }
    *out_len = need;
    *out_count = static_cast<uint64_t>(lines.size());
    if (need > buffer_capacity) {
      return 2;
    }
    char* cursor = out_buffer;
    for (const std::string& line : lines) {
      cursor = std::copy(line.begin(), line.end(), cursor);
      *cursor++ = '\0';
    }
    lines.clear();
    return 0;
  } catch (...) {
    xgbcompat::g_last_error = "xgb_log_drain: unknown exception";
    return 1;
  }
}

}  // extern "C"
