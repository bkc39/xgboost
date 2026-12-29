#include "xgbcompat/detail/old_trees.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "xgbcompat/detail/error.hpp"

namespace xgbcompat::detail {

namespace {

struct Unreadable {};

class Input {
 public:
  explicit Input(std::string_view text) : rest_(text) {}

  [[nodiscard]] std::string_view rest() const {
    return rest_;
  }

  [[nodiscard]] char peek() const {
    if (rest_.empty())
      throw Unreadable{};
    return rest_.front();
  }

  std::string_view take(std::uint64_t n) {
    if (n > rest_.size())
      throw Unreadable{};
    const std::string_view taken = rest_.substr(0, n);
    rest_.remove_prefix(n);
    return taken;
  }

  char next() {
    return take(1).front();
  }

  void expect(char c) {
    if (next() != c)
      throw Unreadable{};
  }

  // Up to the first of `ends`, or to the end.
  std::string_view take_until(std::string_view ends) {
    return take(std::min(rest_.find_first_of(ends), rest_.size()));
  }

  void skip_spaces() {
    rest_.remove_prefix(
        std::min(rest_.find_first_not_of(" \n\r\t"), rest_.size()));
  }

 private:
  std::string_view rest_;
};

// Each reader is in front of a value: `skip` and `string` read one, and so must
// the function that `each_member` and `each_element` call.
class JsonReader {
 public:
  explicit JsonReader(Input in) : in_(in) {}

  // With its escape sequences.
  std::string_view string() {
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

  void skip() {
    in_.skip_spaces();
    switch (in_.peek()) {
      case '"':
        string();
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
    start('{');
    if (ended('}'))
      return;
    do {
      const std::string_view key = string();
      start(':');
      read_value(key);
    } while (another('}'));
  }

  template <typename F>
  void each_element(F read_value) {
    start('[');
    if (ended(']'))
      return;
    do {
      read_value();
    } while (another(']'));
  }

 private:
  void start(char c) {
    in_.skip_spaces();
    in_.expect(c);
  }

  bool ended(char end) {
    in_.skip_spaces();
    if (in_.peek() != end)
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
    std::size_t depth = 0;
    do {
      in_.take_until("\"[]{}");
      const char c = in_.peek();
      if (c == '"') {
        string();
        continue;
      }
      in_.next();
      if (c == '[' || c == '{') {
        ++depth;
      } else {
        --depth;
      }
    } while (depth > 0);
  }

  Input in_;
};

// Universal Binary JSON, as far as XGBoost writes and reads it.
class UbjReader {
 public:
  explicit UbjReader(Input in) : in_(in) {}

  std::string_view string() {
    in_.expect('S');
    return text();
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
        in_.next();
        in_.take(number_size(type));
    }
  }

  template <typename F>
  void each_member(F read_value) {
    in_.expect('{');
    while (in_.peek() != '}')
      read_value(text());
    in_.next();
  }

  // The numbers of a typed array are skipped: they are no values with a type.
  template <typename F>
  void each_element(F read_value) {
    in_.expect('[');
    if (in_.peek() == '$') {
      in_.next();
      const std::uint64_t size = number_size(in_.next());
      const std::uint64_t n = count();
      if (n > UINT64_MAX / size)
        throw Unreadable{};
      in_.take(n * size);
    } else if (in_.peek() == '#') {
      const std::uint64_t n = count();
      for (std::uint64_t i = 0; i < n; ++i)
        read_value();
    } else {
      while (in_.peek() != ']')
        read_value();
      in_.next();
    }
  }

 private:
  static std::uint64_t number_size(char type) {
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
        throw Unreadable{};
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
          const std::string_view digits = in_.string();
          std::from_chars(digits.data(), digits.data() + digits.size(),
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

template <typename Reader>
bool has_old_tree(Input model) {
  try {
    return TreeCheck<Reader>{Reader{model}}.finds_old_tree();
  } catch (const Unreadable&) {
    return false;
  }
}

bool is_json(Input model) {
  try {
    model.expect('{');
    model.skip_spaces();
    return model.peek() == '"';
  } catch (const Unreadable&) {
    return false;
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

}  // namespace

void refuse_old_trees(std::string_view model) {
  const Input input{model};
  if (is_json(input) ? has_old_tree<JsonReader>(input)
                     : has_old_tree<UbjReader>(input)) {
    refuse(
        "the model has multi-output trees of an older XGBoost, which this "
        "version cannot read; train it again");
  }
}

void refuse_old_trees_of_file(const char* path) {
  refuse_old_trees(contents(path));
}

}  // namespace xgbcompat::detail
