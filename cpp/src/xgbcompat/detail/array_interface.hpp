#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>

namespace xgbcompat {

// The array interface of a contiguous row-major array.  Refuses NULL unless
// the array is empty, and a shape whose size in bytes overflows.  The string
// holds the address, so it must not outlive the call that was given `data`.
[[gnu::visibility("hidden")]] std::string array_interface(
    const char* name, const float* data,
    std::initializer_list<std::uint64_t> shape);
[[gnu::visibility("hidden")]] std::string array_interface(
    const char* name, const std::uint32_t* data,
    std::initializer_list<std::uint64_t> shape);
[[gnu::visibility("hidden")]] std::string array_interface(
    const char* name, const std::uint64_t* data,
    std::initializer_list<std::uint64_t> shape);

// The JSON list of the array interfaces of `ncol` columns of `nrow` floats.
[[gnu::visibility("hidden")]] std::string column_interfaces(
    const float* const* columns, std::uint64_t ncol, std::uint64_t nrow);

}  // namespace xgbcompat
