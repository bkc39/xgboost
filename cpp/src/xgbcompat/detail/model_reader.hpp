#pragma once

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <system_error>
#include <vector>

#include "xgbcompat/detail/model_input.hpp"

namespace xgbcompat::detail {

template <typename T>
std::optional<T> parse_integer(std::string_view word) {
  const char* const end = std::to_address(word.end());
  T value = 0;
  const auto [after, error] =
      std::from_chars(std::to_address(word.begin()), end, value);
  if (error != std::errc{} || after != end)
    return std::nullopt;
  return value;
}

// Each reader is in front of a value, which `skip`, `string`, `numbers`,
// `integers`, `each_member` and `each_element` read, and so must the function
// that the last two call.  They skip a value of another kind.
//
// `numbers` gives how many numbers an array has, and `integers` whether it has
// nothing but integers, which it adds to `out`; true and false are 1 and 0.
// `version` is whether there is an array of integers, each with its type.
class JsonReader {
 public:
  explicit JsonReader(Input in) : in_(in) {}

  // With its escape sequences.
  std::optional<std::string_view> string() {
    if (is('"'))
      return text();
    skip();
    return std::nullopt;
  }

  std::optional<std::size_t> numbers() {
    std::size_t count = 0;
    const bool all = each_word([&](std::string_view) {
      ++count;
      return true;
    });
    return all ? std::optional(count) : std::nullopt;
  }

  bool integers(std::vector<std::int64_t>& out) {
    return each_word([&](std::string_view word) {
      const bool flag = word == "true" || word == "false";
      const auto value = flag ? std::optional<std::int64_t>(word == "true")
                              : parse_integer<std::int64_t>(word);
      if (value)
        out.push_back(*value);
      return value.has_value();
    });
  }

  bool version() {
    return each_word([](std::string_view word) {
      return parse_integer<std::int64_t>(word).has_value();
    });
  }

  void skip() {
    in_.skip_spaces();
    switch (in_.peek()) {
      case '"':
        text();
        break;
      case '{':
      case '[':
        skip_nested();
        break;
      default:
        in_.take_until(kAfterNumber);
    }
  }

  template <typename F>
  void each_member(F read_value) {
    if (!is('{')) {
      skip();
      return;
    }
    depth_.enter(in_);
    in_.next();
    if (!ended('}')) {
      do {
        const std::string_view key = text();
        start(':');
        read_value(key);
      } while (another('}'));
    }
    depth_.leave();
  }

  template <typename F>
  void each_element(F read_value) {
    if (!is('[')) {
      skip();
      return;
    }
    depth_.enter(in_);
    in_.next();
    if (!ended(']')) {
      do {
        read_value();
      } while (another(']'));
    }
    depth_.leave();
  }

 private:
  // Whether there is an array of numbers and names, all of which `read` takes.
  template <typename F>
  bool each_word(F read) {
    bool all = is('[');
    each_element([&] {
      in_.skip_spaces();
      const std::string_view word = in_.take_until(kAfterWord);
      all = all && !word.empty() && read(word);
      if (word.empty() && in_.peek() != ']')
        skip();
    });
    return all;
  }

  std::string_view text() {
    start('"');
    const std::string_view text = in_.rest();
    in_.take_until(kInText);
    while (in_.peek() == '\\') {
      in_.take(2);
      in_.take_until(kInText);
    }
    const std::size_t length = text.size() - in_.rest().size();
    in_.expect('"');
    return text.substr(0, length);
  }

  void start(char c) {
    in_.skip_spaces();
    in_.expect(c);
  }

  bool is(char c) {
    in_.skip_spaces();
    return in_.peek() == c;
  }

  bool ended(char end) {
    if (!is(end))
      return false;
    in_.next();
    return true;
  }

  bool another(char end) {
    if (ended(end))
      return false;
    in_.expect(',');
    // XGBoost takes [1,] but not [1, ] or {"a":1,}.
    if (end != ']' || in_.peek() != ']')
      return true;
    in_.next();
    return false;
  }

  void skip_nested() {
    const std::size_t outside = depth_.value();
    do {
      in_.take_until(kNests);
      const char c = in_.peek();
      if (c == '"') {
        text();
        continue;
      }
      if (c == '[' || c == '{') {
        depth_.enter(in_);
      } else {
        depth_.leave();
      }
      in_.next();
    } while (depth_.value() > outside);
  }

  Input in_;
  Depth depth_;
};

// Universal Binary JSON, as far as XGBoost writes and reads it.
class UbjReader {
 public:
  explicit UbjReader(Input in) : in_(in) {}

  std::optional<std::string_view> string() {
    if (in_.peek() == 'S') {
      in_.next();
      return text();
    }
    skip();
    return std::nullopt;
  }

  void skip() {
    const char type = in_.peek();
    switch (type) {
      case 'S':
        string();
        break;
      case '{':
        each_member([this](std::string_view) { skip(); });
        break;
      case '[':
        each_element([this] { skip(); });
        break;
      case 'Z':
      case 'T':
      case 'F':
        in_.next();
        break;
      default:
        in_.take(1 + number_size(type));
    }
  }

  template <typename F>
  void each_member(F read_value) {
    if (in_.peek() != '{') {
      skip();
      return;
    }
    depth_.enter(in_);
    in_.next();
    while (in_.peek() != '}')
      read_value(text());
    in_.next();
    depth_.leave();
  }

  // The numbers of a typed array are no values with a type, so `read_block`
  // gets their type and their bytes.
  template <typename F, typename G>
  void each_element(F read_value, G read_block) {
    if (in_.peek() != '[') {
      skip();
      return;
    }
    depth_.enter(in_);
    in_.next();
    if (in_.peek() == '$') {
      in_.next();
      typed(read_block);
    } else if (in_.peek() == '#') {
      const std::uint64_t n = count();
      in_.require(n);
      for (std::uint64_t i = 0; i < n; ++i)
        read_value();
    } else {
      while (in_.peek() != ']')
        read_value();
      in_.next();
    }
    depth_.leave();
  }

  template <typename F>
  void each_element(F read_value) {
    each_element(read_value, [](char, std::string_view) {});
  }

  std::optional<std::size_t> numbers() {
    std::size_t count = 0;
    bool all = in_.peek() == '[';
    each_element(
        [&] {
          all = all && kNumbers.has(in_.peek());
          skip();
          ++count;
        },
        [&](char type, std::string_view bytes) {
          count = bytes.size() / number_size(type);
        });
    return all ? std::optional(count) : std::nullopt;
  }

  bool integers(std::vector<std::int64_t>& out) {
    bool all = in_.peek() == '[';
    each_element(
        [&] {
          const char type = in_.peek();
          if (type == 'T' || type == 'F') {
            out.push_back(type == 'T' ? 1 : 0);
            in_.next();
          } else if (kIntegers.has(type)) {
            in_.next();
            all = append(type, in_.take(number_size(type)), out) && all;
          } else {
            all = false;
            skip();
          }
        },
        [&](char type, std::string_view bytes) {
          all = kIntegers.has(type) && append(type, bytes, out);
        });
    return all;
  }

  // Whether there is an array of 32-bit floats, which it adds to `out`.
  bool floats(std::vector<float>& out) {
    bool all = in_.peek() == '[';
    each_element(
        [&] {
          all = false;
          skip();
        },
        [&](char type, std::string_view bytes) {
          all = type == 'd';
          for (std::size_t i = 0; all && i < bytes.size(); i += sizeof(float))
            out.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(
                big_endian(bytes.substr(i, sizeof(float))))));
        });
    return all;
  }

  bool version() {
    bool all = in_.peek() == '[';
    each_element(
        [&] {
          all = all && kIntegers.has(in_.peek());
          skip();
        },
        [&](char, std::string_view) { all = false; });
    return all;
  }

 private:
  static constexpr Bytes kIntegers{"iUCIlL"};
  static constexpr Bytes kNumbers{"iUCIlLdD"};

  template <typename F>
  void typed(F read_block) {
    const char type = in_.peek();
    const std::uint64_t size = number_size(type);
    in_.next();
    const std::uint64_t n = count();
    in_.require(n);
    read_block(type, in_.take(n * size));
  }

  // A char above 127 is negative to XGBoost on some platforms only.
  static bool append(char type, std::string_view bytes,
                     std::vector<std::int64_t>& out) {
    if (type == 'C' && std::ranges::any_of(bytes, [](char byte) {
          return static_cast<unsigned char>(byte) > 0x7f;
        }))
      return false;
    switch (type) {
      case 'U':
        append_as<std::uint8_t>(bytes, out);
        break;
      case 'I':
        append_as<std::int16_t>(bytes, out);
        break;
      case 'l':
        append_as<std::int32_t>(bytes, out);
        break;
      case 'L':
        append_as<std::int64_t>(bytes, out);
        break;
      default:
        append_as<std::int8_t>(bytes, out);
    }
    return true;
  }

  static std::uint64_t big_endian(std::string_view bytes) {
    std::uint64_t n = 0;
    for (const char byte : bytes)
      n = (n << 8) | static_cast<unsigned char>(byte);
    return n;
  }

  template <typename T>
  static void append_as(std::string_view bytes,
                        std::vector<std::int64_t>& out) {
    out.reserve(out.size() + (bytes.size() / sizeof(T)));
    for (std::size_t i = 0; i < bytes.size(); i += sizeof(T))
      out.push_back(static_cast<T>(big_endian(bytes.substr(i, sizeof(T)))));
  }

  [[nodiscard]] std::uint64_t number_size(char type) const {
    switch (type) {
      case 'i':
      case 'U':
      case 'C':
        return 1;
      case 'I':
        return 2;
      case 'l':
      case 'd':
        return 4;
      case 'L':
      case 'D':
        return 8;
      default:
        in_.fail(Problem::kDamage);
    }
  }

  std::uint64_t length() {
    in_.expect('L');
    return big_endian(in_.take(8));
  }

  std::uint64_t count() {
    in_.expect('#');
    return length();
  }

  std::string_view text() {
    return in_.take(length());
  }

  Input in_;
  Depth depth_;
};

}  // namespace xgbcompat::detail
