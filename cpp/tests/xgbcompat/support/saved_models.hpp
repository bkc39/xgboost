#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xgbcompat/xgbcompat.hpp"

namespace xgbcompat_test_support {

inline const std::vector<std::string> kFormats = {"json", "ubj", "snapshot"};

inline std::string save(xgb_booster_t booster, const std::string& format) {
  const std::string config = R"({"format":")" + format + R"("})";
  const auto fill = [&](std::uint64_t capacity, char* out, std::uint64_t* len) {
    return format == "snapshot"
               ? xgb_booster_serialize_to_buffer(booster, capacity, out, len)
               : xgb_booster_save_model_to_buffer(booster, config.c_str(),
                                                  capacity, out, len);
  };
  std::uint64_t len = 0;
  EXPECT_EQ(fill(0, nullptr, &len), 2) << xgb_last_error();
  std::string saved(len, '\0');
  EXPECT_EQ(fill(saved.size(), saved.data(), &len), 0) << xgb_last_error();
  return saved;
}

inline int load_into(xgb_booster_t booster, const std::string& saved,
                     const std::string& format) {
  return format == "snapshot" ? xgb_booster_unserialize_from_buffer(
                                    booster, saved.data(), saved.size())
                              : xgb_booster_load_model_from_buffer(
                                    booster, saved.data(), saved.size());
}

// The error, which is empty if there was none.
inline std::string load(const std::string& saved, const std::string& format) {
  xgb_booster_t booster = xgb_booster_create(nullptr, 0);
  const int status = load_into(booster, saved, format);
  std::string error = status == 0 ? "" : xgb_last_error();
  xgb_booster_free(booster);
  return error;
}

// Of the same length, so that the binary formats stay valid.
inline std::string without_field(std::string saved, const std::string& field) {
  std::string other = field;
  other.back() = '_';
  std::size_t at = 0;
  while ((at = saved.find(field, at)) != std::string::npos) {
    saved.replace(at, field.size(), other);
  }
  return saved;
}

inline std::string big_endian(std::uint64_t n, std::size_t size = 8) {
  std::string bytes;
  for (std::size_t i = size; i > 0; --i) {
    bytes += static_cast<char>((n >> (8 * (i - 1))) & 0xff);
  }
  return bytes;
}

// Where the values of the fields with this name are.
inline std::vector<std::size_t> places(const std::string& saved,
                                       const std::string& name, bool json) {
  const std::string field =
      json ? "\"" + name + "\":" : big_endian(name.size()) + name;
  std::vector<std::size_t> places;
  for (std::size_t at = saved.find(field); at != std::string::npos;
       at = saved.find(field, at + 1)) {
    places.push_back(at + field.size());
  }
  return places;
}

// A snapshot has the settings of training before its model.
struct Setting {
  std::string field;
  std::size_t place;
  std::string value;
};

inline std::string with_setting(std::string saved, const Setting& setting,
                                bool json) {
  auto found = places(saved, setting.field, json);
  std::erase_if(found, [model = places(saved, "Model", json)](std::size_t at) {
    return !model.empty() && at < model.front();
  });
  const std::size_t at = found.at(setting.place);
  if (json) {
    saved.replace(at + 1, saved.find('"', at + 1) - at - 1, setting.value);
  } else {
    const auto size = static_cast<unsigned char>(saved.at(at + 9));
    saved.replace(at + 2, 8 + size,
                  big_endian(setting.value.size()) + setting.value);
  }
  return saved;
}

struct Element {
  std::size_t at;
  std::size_t size;
};

inline std::vector<Element> json_elements(const std::string& saved,
                                          std::size_t at) {
  std::vector<Element> elements;
  while (at < saved.size() && saved[at] != ']' && saved[at + 1] != ']') {
    const std::size_t end = saved.find_first_of(",]", ++at);
    elements.push_back({at, end - at});
    at = end;
  }
  return elements;
}

inline std::size_t number_size(char type) {
  constexpr std::string_view kTypes = "iUIldLD";
  constexpr std::size_t kSizes[] = {1, 1, 2, 4, 4, 8, 8};
  return kSizes[kTypes.find(type)];
}

// A typed array is [$ type #L count numbers; another is [#L count, and each of
// its numbers comes after its type.
inline std::vector<Element> ubjson_elements(const std::string& saved,
                                            std::size_t at) {
  std::vector<Element> elements;
  const bool typed = saved[at + 1] == '$';
  const std::size_t head = at + (typed ? 5 : 3);
  std::size_t count = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    count = (count << 8) | static_cast<unsigned char>(saved[head + i]);
  }
  at = head + 8;
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t size = number_size(typed ? saved[head - 3] : saved[at++]);
    elements.push_back({at, size});
    at += size;
  }
  return elements;
}

// Of the array of numbers at `at`.
inline std::vector<Element> elements(const std::string& saved, std::size_t at,
                                     bool json) {
  return json ? json_elements(saved, at) : ubjson_elements(saved, at);
}

inline void set_element(std::string& saved, Element element, std::int64_t value,
                        bool json) {
  saved.replace(
      element.at, element.size,
      json ? std::to_string(value)
           : big_endian(static_cast<std::uint64_t>(value), element.size));
}

inline void expect_sound(const Model& m) {
  for (const auto& format : kFormats)
    EXPECT_EQ(load(save(m.booster, format), format), "") << format;
}

}  // namespace xgbcompat_test_support
