#include "xgbcompat/detail/model_check.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "xgbcompat/detail/error.hpp"

namespace xgbcompat::detail {

namespace {

enum class Problem { kDamage, kDepth };

struct Unreadable {
  Problem problem;
  std::size_t at;
};

// XGBoost reads a value within another by recursion; its own models nest 8
// deep.
constexpr std::size_t kMaxDepth = 64;

constexpr std::string_view kSpaces = " \n\r\t";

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
  std::string_view take_until(std::string_view ends) {
    return take(std::min(rest_.find_first_of(ends), rest_.size()));
  }

  void skip_spaces() {
    rest_.remove_prefix(
        std::min(rest_.find_first_not_of(kSpaces), rest_.size()));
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

// Each reader is in front of a value, which `skip`, `string`, `each_member` and
// `each_element` read, and so must the function that the last two call.  They
// skip a value of another kind.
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
        in_.take_until(",]} \n\r\t");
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
  std::string_view text() {
    start('"');
    const std::string_view text = in_.rest();
    in_.take_until("\"\\");
    while (in_.peek() == '\\') {
      in_.take(2);
      in_.take_until("\"\\");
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
    return true;
  }

  void skip_nested() {
    const std::size_t outside = depth_.value();
    do {
      in_.take_until("\"[]{}");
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

  // The numbers of a typed array are skipped: they are no values with a type.
  template <typename F>
  void each_element(F read_value) {
    if (in_.peek() != '[') {
      skip();
      return;
    }
    depth_.enter(in_);
    in_.next();
    if (in_.peek() == '$') {
      in_.next();
      const std::uint64_t size = number_size(in_.peek());
      in_.next();
      const std::uint64_t n = count();
      in_.require(n);
      in_.take(n * size);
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

 private:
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
    std::uint64_t n = 0;
    for (const char byte : in_.take(8)) {
      n = (n << 8) | static_cast<unsigned char>(byte);
    }
    return n;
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

constexpr std::array<std::string_view, 3> kNewFields{
    "leaf_weights", "loss_changes", "sum_hessian"};

template <typename Reader>
class TreeCheck {
 public:
  explicit TreeCheck(Reader in) : in_(in) {}

  bool finds_old_tree() {
    in_.each_member([this](std::string_view key) {
      if (key == "learner") {
        learner();
      } else if (key == "Model") {
        within("learner", [this] { learner(); });
      } else {
        in_.skip();
      }
    });
    return found_;
  }

 private:
  template <typename F>
  void within(std::string_view name, F read_value) {
    in_.each_member([&](std::string_view key) {
      if (key == name) {
        read_value();
      } else {
        in_.skip();
      }
    });
  }

  void learner() {
    within("gradient_booster", [this] {
      in_.each_member([this](std::string_view key) {
        if (key == "model") {
          trees();
        } else if (key == "gbtree") {  // of a dart booster
          within("model", [this] { trees(); });
        } else {
          in_.skip();
        }
      });
    });
  }

  void trees() {
    within("trees", [this] { in_.each_element([this] { tree(); }); });
  }

  void tree() {
    std::size_t new_fields = 0;
    int outputs = 1;
    in_.each_member([&](std::string_view key) {
      if (key == "tree_param") {
        within("size_leaf_vector", [&] {
          if (const auto digits = in_.string())
            std::from_chars(digits->data(), digits->data() + digits->size(),
                            outputs);
        });
      } else {
        new_fields += static_cast<std::size_t>(
            std::count(kNewFields.begin(), kNewFields.end(), key));
        in_.skip();
      }
    });
    if (outputs > 1 && new_fields < kNewFields.size())
      found_ = true;
  }

  Reader in_;
  bool found_ = false;
};

// XGBoost says what is wrong with JSON, but it reads a number past the end.
bool is_cut_off(std::string_view json) {
  return json[json.find_last_not_of(kSpaces)] != '}';
}

template <typename Reader>
void check_as(std::string_view model) {
  bool found = false;
  try {
    found = TreeCheck<Reader>{Reader{Input{model}}}.finds_old_tree();
  } catch (const Unreadable& e) {
    const std::string at = " at byte " + std::to_string(e.at);
    if (e.problem == Problem::kDepth) {
      refuse("the model has values nested more than " +
             std::to_string(kMaxDepth) + " deep" + at);
    }
    if (std::is_same_v<Reader, UbjReader> || is_cut_off(model))
      refuse("the model is damaged or cut off" + at);
    return;
  }
  if (found) {
    refuse(
        "the model has multi-output trees of an older XGBoost, which this "
        "version cannot read; train it again");
  }
}

// Empty if the file cannot be read.
std::string contents(const char* path) {
  try {
    // XGBoost opens this path, in which "missing/.." is nothing.
    const auto opened = std::filesystem::weakly_canonical(path);
    std::string text(std::filesystem::file_size(opened), '\0');
    std::ifstream file(opened, std::ios::binary);
    file.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<std::size_t>(file.gcount()));
    return text;
  } catch (const std::exception&) {
    return {};
  }
}

void check_object(std::string_view model) {
  const std::size_t first = model.find_first_not_of(kSpaces, 1);
  if (first == std::string_view::npos)
    return;
  if (model[first] == '"') {
    check_as<JsonReader>(model);
  } else if (model[first] == 'L') {
    check_as<UbjReader>(model);
  }
}

}  // namespace

void check_model(std::string_view model) {
  if (!model.starts_with('{'))
    refuse("the model is neither JSON nor UBJSON: its first byte is not {");
  check_object(model);
}

void check_model_file(const char* path) {
  const std::string model = contents(path);
  if (model.starts_with('{'))
    check_object(model);
}

}  // namespace xgbcompat::detail
