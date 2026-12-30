#include "xgbcompat/detail/array_interface.hpp"

#include <bit>
#include <limits>

#include "xgbcompat/detail/error.hpp"

namespace {

static_assert(std::endian::native == std::endian::little);

std::string describe(const char* name, const void* data, const char* type,
                     std::uint64_t width,
                     std::initializer_list<std::uint64_t> shape) {
  std::string dimensions;
  std::uint64_t size = width;
  for (const std::uint64_t dimension : shape) {
    if (dimension != 0 &&
        size > std::numeric_limits<std::uint64_t>::max() / dimension) {
      xgbcompat::refuse("the size of " + std::string(name) + " overflows");
    }
    size *= dimension;
    dimensions += (dimensions.empty() ? "" : ",") + std::to_string(dimension);
  }
  if (!data && size > 0) {
    xgbcompat::refuse(std::string(name) + " is null");
  }
  return "{\"version\":3,\"typestr\":\"" + std::string(type) +
         "\",\"shape\":[" + dimensions + "],\"data\":[" +
         std::to_string(reinterpret_cast<std::uintptr_t>(data)) + ",true]}";
}

}  // namespace

namespace xgbcompat {

std::string array_interface(const char* name, const float* data,
                            std::initializer_list<std::uint64_t> shape) {
  return describe(name, data, "<f4", sizeof(*data), shape);
}

std::string array_interface(const char* name, const std::uint32_t* data,
                            std::initializer_list<std::uint64_t> shape) {
  return describe(name, data, "<u4", sizeof(*data), shape);
}

std::string array_interface(const char* name, const std::uint64_t* data,
                            std::initializer_list<std::uint64_t> shape) {
  return describe(name, data, "<u8", sizeof(*data), shape);
}

std::string column_interfaces(const float* const* columns, std::uint64_t ncol,
                              std::uint64_t nrow) {
  if (ncol == 0) {
    refuse("there are no columns");
  }
  if (!columns) {
    refuse("columns is null");
  }
  std::string list;
  for (std::uint64_t i = 0; i < ncol; ++i) {
    const std::string name = "columns[" + std::to_string(i) + "]";
    list += (i == 0 ? "[" : ",") +
            array_interface(name.c_str(), columns[i], {nrow});
  }
  return list + "]";
}

}  // namespace xgbcompat
