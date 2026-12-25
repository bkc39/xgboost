#pragma once

#include <stdint.h>

namespace xgbcompat::detail {

uint64_t nul_separated_size(const char** values, uint64_t count);
void copy_nul_separated(const char** values, uint64_t count, char* out_buffer);

}  // namespace xgbcompat::detail

namespace xgbcompat {
using detail::copy_nul_separated;
using detail::nul_separated_size;
}  // namespace xgbcompat
