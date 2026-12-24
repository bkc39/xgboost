#include "xgbcompat/detail/sparse.hpp"

#include <charconv>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#include "xgbcompat/detail/error.hpp"

namespace {

[[noreturn]] void refuse(const std::string& problem) {
  xgbcompat::g_last_error = "invalid argument: " + problem;
  throw std::invalid_argument(xgbcompat::g_last_error);
}

std::string at(const char* name, std::uint64_t position, std::uint64_t value) {
  return std::string(name) + "[" + std::to_string(position) + "] is " +
         std::to_string(value);
}

struct Array {
  const char* name;
  const unsigned char* data;
  std::uint64_t length;
  char kind;
  std::uint64_t width;
};

// Reads the part of JSON that an array interface needs.  XGBoost applies
// strides twice to a row's offset, and those of a 16-byte element wrongly even
// when the array is contiguous.
class InterfaceReader {
 public:
  InterfaceReader(const char* name, const char* json)
      : name_(name), at_(json), end_(json + std::strlen(json)) {}

  Array read() {
    Array array{name_, nullptr, 0, '\0', 0};
    bool has_data = false;
    bool has_shape = false;
    std::optional<std::uint64_t> stride;
    expect('{');
    do {
      const std::string key = string();
      expect(':');
      if (key == "data") {
        expect('[');
        array.data = reinterpret_cast<const unsigned char*>(
            static_cast<std::uintptr_t>(integer()));
        expect(',');
        skip_value();
        expect(']');
        has_data = true;
      } else if (key == "shape") {
        array.length = only_integer();
        has_shape = true;
      } else if (key == "strides" && peek() == '[') {
        stride = only_integer();
      } else if (key == "typestr") {
        read_type(array);
      } else {
        skip_value();
      }
    } while (accept(','));
    expect('}');
    const bool contiguous =
        !stride || (*stride == array.width && array.width != 16);
    const bool addressed = array.length == 0 || array.data;
    if (!has_data || !has_shape || array.width == 0 || !contiguous ||
        !addressed) {
      fail();
    }
    return array;
  }

 private:
  [[noreturn]] void fail() const {
    refuse(std::string(name_) +
           " is not the array interface of a contiguous one-dimensional array");
  }

  char peek() {
    at_ += std::strspn(at_, " \t\r\n");
    return *at_;
  }

  bool accept(char wanted) {
    if (peek() != wanted) {
      return false;
    }
    ++at_;
    return true;
  }

  void expect(char wanted) {
    if (!accept(wanted)) {
      fail();
    }
  }

  std::string string() {
    expect('"');
    const char* start = at_;
    at_ += std::strcspn(at_, "\"\\");
    const std::string text(start, at_);
    expect('"');
    return text;
  }

  std::uint64_t integer() {
    peek();
    std::uint64_t value = 0;
    const auto [rest, problem] = std::from_chars(at_, end_, value);
    if (problem != std::errc()) {
      fail();
    }
    at_ = rest;
    return value;
  }

  std::uint64_t only_integer() {
    expect('[');
    const std::uint64_t value = integer();
    expect(']');
    return value;
  }

  void read_type(Array& array) {
    const std::string type = string();
    if (type.size() < 3 || type[0] == '>') {
      fail();
    }
    array.kind = type[1];
    std::from_chars(type.data() + 2, type.data() + type.size(), array.width);
  }

  void skip_value() {
    int depth = 0;
    do {
      const char c = peek();
      if (c == '\0') {
        fail();
      } else if (c == '"') {
        string();
      } else {
        depth += (c == '[' || c == '{') - (c == ']' || c == '}');
        ++at_;
      }
    } while (depth > 0 || !std::strchr(",]}", peek()));
  }

  const char* name_;
  const char* at_;
  const char* end_;
};

template <typename T>
std::uint64_t element(const Array& array, std::uint64_t position) {
  T value;
  std::memcpy(&value, array.data + position * sizeof(T), sizeof(T));
  return static_cast<std::uint64_t>(value);
}

template <typename Check>
void with_element_type(const Array& array, const Check& check) {
  const bool is_signed = array.kind == 'i';
  if (is_signed || array.kind == 'u') {
    switch (array.width) {
      case 1:
        return is_signed ? check(std::int8_t{}) : check(std::uint8_t{});
      case 2:
        return is_signed ? check(std::int16_t{}) : check(std::uint16_t{});
      case 4:
        return is_signed ? check(std::int32_t{}) : check(std::uint32_t{});
      case 8:
        return is_signed ? check(std::int64_t{}) : check(std::uint64_t{});
      default:
        break;
    }
  }
  refuse(std::string(array.name) + " does not hold integers");
}

template <typename T>
void check_offsets(const Array& indptr, std::uint64_t count) {
  std::uint64_t previous = element<T>(indptr, 0);
  if (previous != 0) {
    refuse(at("indptr", 0, previous) + ", not 0");
  }
  for (std::uint64_t i = 1; i < indptr.length; ++i) {
    const std::uint64_t offset = element<T>(indptr, i);
    if (offset < previous) {
      refuse(at("indptr", i, offset) + ", but " +
             at("indptr", i - 1, previous));
    }
    previous = offset;
  }
  if (previous != count) {
    refuse(at("indptr", indptr.length - 1, previous) +
           ", but data has length " + std::to_string(count));
  }
}

template <typename T>
void check_indices(const Array& indices, const char* bound_name,
                   std::uint64_t bound) {
  for (std::uint64_t i = 0; i < indices.length; ++i) {
    const std::uint64_t index = element<T>(indices, i);
    if (index >= bound) {
      refuse(at("indices", i, index) + ", but " + bound_name + " is " +
             std::to_string(bound));
    }
  }
}

}  // namespace

namespace xgbcompat {

void check_sparse(const char* indptr_json, const char* indices_json,
                  const char* data_json, const char* bound_name,
                  std::uint64_t bound) {
  const Array indptr = InterfaceReader("indptr", indptr_json).read();
  const Array indices = InterfaceReader("indices", indices_json).read();
  const Array data = InterfaceReader("data", data_json).read();
  if (indptr.length == 0) {
    refuse("indptr is empty");
  }
  if (indices.length != data.length) {
    refuse("indices has length " + std::to_string(indices.length) +
           ", but data has length " + std::to_string(data.length));
  }
  with_element_type(indptr, [&](auto zero) {
    check_offsets<decltype(zero)>(indptr, data.length);
  });
  with_element_type(indices, [&](auto zero) {
    check_indices<decltype(zero)>(indices, bound_name, bound);
  });
}

}  // namespace xgbcompat
