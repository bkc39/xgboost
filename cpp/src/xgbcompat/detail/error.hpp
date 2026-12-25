#pragma once

#include <string>

namespace xgbcompat {

// Thread-local buffer surfaced through xgb_last_error().
extern thread_local std::string g_last_error;

void check(int rc, const char* where);
// Sets g_last_error to "invalid argument: <problem>" and throws.
[[noreturn]] void refuse(const std::string& problem);
std::string last_error();

}  // namespace xgbcompat
