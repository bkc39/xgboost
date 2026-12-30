#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace xgbcompat::detail {

enum class Problem : std::uint8_t { kDamage, kDepth };

struct Unreadable {
  Problem problem;
  std::size_t at;
};

// XGBoost reads a value within another by recursion; its own models nest 8
// deep.
inline constexpr std::size_t kMaxDepth = 64;

class Bytes {
 public:
  explicit constexpr Bytes(std::string_view chars) {
    for (const char c : chars)
      has_.at(static_cast<unsigned char>(c)) = true;
  }

  [[nodiscard]] constexpr bool has(char c) const {
    return has_[static_cast<unsigned char>(c)];
  }

 private:
  std::array<bool, 256> has_{};
};

inline constexpr std::string_view kSpaces = " \n\r\t";
inline constexpr Bytes kSpace{kSpaces};
inline constexpr Bytes kAfterNumber{",]} \n\r\t"};
inline constexpr Bytes kAfterWord{",]} \n\r\t\"[{"};
inline constexpr Bytes kInText{"\"\\"};
inline constexpr Bytes kNests{"\"[]{}"};

class Input {
 public:
  explicit Input(std::string_view text) : size_(text.size()), rest_(text) {}

  [[noreturn]] void fail(Problem problem) const {
    throw Unreadable{problem, size_ - rest_.size()};
  }

  [[nodiscard]] std::string_view rest() const {
    return rest_;
  }

  [[nodiscard]] char peek() const {
    if (rest_.empty())
      fail(Problem::kDamage);
    return rest_.front();
  }

  // That there are `n` more bytes.
  void require(std::uint64_t n) const {
    if (n > rest_.size())
      fail(Problem::kDamage);
  }

  std::string_view take(std::uint64_t n) {
    require(n);
    const std::string_view taken = rest_.substr(0, n);
    rest_.remove_prefix(n);
    return taken;
  }

  char next() {
    return take(1).front();
  }

  void expect(char c) {
    if (peek() != c)
      fail(Problem::kDamage);
    next();
  }

  // Up to the first of `ends`, or to the end.
  std::string_view take_until(const Bytes& ends) {
    const auto length = std::find_if(rest_.begin(), rest_.end(),
                                     [&](char c) { return ends.has(c); }) -
                        rest_.begin();
    return take(static_cast<std::uint64_t>(length));
  }

  void skip_spaces() {
    while (!rest_.empty() && kSpace.has(rest_.front()))
      rest_.remove_prefix(1);
  }

 private:
  std::size_t size_;
  std::string_view rest_;
};

class Depth {
 public:
  void enter(const Input& in) {
    if (depth_ == kMaxDepth)
      in.fail(Problem::kDepth);
    ++depth_;
  }

  void leave() {
    --depth_;
  }

  [[nodiscard]] std::size_t value() const {
    return depth_;
  }

 private:
  std::size_t depth_ = 0;
};

}  // namespace xgbcompat::detail
