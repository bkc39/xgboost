#include "xgbcompat/detail/model_check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/detail/model_reader.hpp"
#include "xgbcompat/detail/tree_check.hpp"

namespace xgbcompat::detail {

namespace {

constexpr std::string_view kOldTrees =
    "the model has multi-output trees of an older XGBoost, which this version "
    "cannot read; train it again";

// XGBoost reads a setting from a stream: " +5 " is 5.  The largest is that of
// num_feature; it refuses more than 2147483647 of the others.
Setting whole_number(std::string_view text) {
  text.remove_prefix(std::min(text.find_first_not_of(kSpaces), text.size()));
  text = text.substr(0, text.find_last_not_of(kSpaces) + 1);
  if (text.starts_with('+'))
    text.remove_prefix(1);
  const auto value = parse_integer<std::int64_t>(text);
  const bool fits = value && *value >= 0 &&
                    *value <= std::numeric_limits<std::uint32_t>::max();
  return fits ? value : std::nullopt;
}

template <typename Reader>
class ModelCheck {
 public:
  explicit ModelCheck(Reader in) : in_(in) {}

  // What is wrong with the model, or nothing.  It reads all of the model first:
  // that the model is cut off explains more.
  std::string problem() {
    members([this](std::string_view key) {
      if (key == "Model") {  // of a snapshot
        members([this](std::string_view name) {
          return name == "learner" ? learner() : name == "version" && version();
        });
      } else if (key == "Config") {
        members([this](std::string_view name) {
          return name == "version" && version();
        });
      } else {
        return key == "learner" ? learner() : key == "version" && version();
      }
      return true;
    });
    return has_old_trees_ ? std::string(kOldTrees) : problem_;
  }

  // What `problem` has read.
  [[nodiscard]] const Learner& result() const {
    return learner_;
  }

 private:
  // `read_value` reads the value of a name that it knows, and returns whether
  // it does.  XGBoost takes the first of two members with the same name in one
  // format, and the last in the other.
  template <typename F>
  void members(F read_value) {
    std::vector<std::string_view> names;
    in_.each_member([&](std::string_view key) {
      if (!read_value(key)) {
        in_.skip();
      } else if (std::ranges::find(names, key) != names.end()) {
        damage("there are two values for " + std::string(key));
      } else {
        names.push_back(key);
      }
    });
  }

  void damage(const std::string& what) {
    if (!problem_.empty())
      return;
    problem_ = "the model is damaged: ";
    if (tree_)
      problem_ += "tree " + std::to_string(*tree_) + ": ";
    problem_ += what;
  }

  template <typename F>
  void check(F check_numbers) {
    try {
      check_numbers();
    } catch (const Damaged& e) {
      damage(e.what);
    }
  }

  template <typename Owner, typename Value, std::size_t N>
  bool read_field(std::string_view key, Owner& owner,
                  const std::array<Field<Owner, Value>, N>& fields) {
    const auto field =
        std::ranges::find(fields, key, &Field<Owner, Value>::name);
    if (field == fields.end())
      return false;
    read(key, owner.*(field->value));
    return true;
  }

  // XGBoost keeps a setting as text, and says so if it is not.
  void read(std::string_view key, Setting& setting) {
    if (const auto digits = in_.string()) {
      setting = whole_number(*digits);
      if (!setting)
        damage(std::string(key) + " is not a whole number");
    }
  }

  void read(std::string_view /*name*/, Integers& field) {
    field = {.given = true, .whole = false, .values = {}};
    field.whole = in_.integers(field.values);
  }

  void read(std::string_view /*name*/, Numbers& field) {
    field = {.given = true, .size = in_.numbers()};
  }

  // XGBoost prints all of a model with another version, and an array of doubles
  // anywhere in it then ends the process.
  bool version() {
    if (!in_.version())
      damage("version is not a list of whole numbers");
    return true;
  }

  bool learner() {
    learner_ = {};
    members([this](std::string_view key) {
      if (key == "learner_model_param") {
        learner_.has_settings = true;
        members([this](std::string_view name) {
          return read_field(name, learner_, kLearnerSettings);
        });
      } else if (key == "gradient_booster") {
        members([this](std::string_view name) { return booster(name); });
      } else {
        return false;
      }
      return true;
    });
    check([this] { check_learner(learner_); });
    return true;
  }

  bool booster(std::string_view key) {
    if (key == "model") {
      model();
    } else if (key == "gbtree") {  // of an old dart booster
      members(
          [this](std::string_view name) { return name == "model" && model(); });
    } else if (key == "name") {
      learner_.linear = in_.string() == "gblinear";
    } else {
      return read_field(key, learner_, kBoosterNumbers);
    }
    return true;
  }

  bool model() {
    if (learner_.has_model)
      damage("there are two values for model");
    learner_.has_model = true;
    members([this](std::string_view key) {
      if (key == "trees") {
        learner_.has_trees = true;
        in_.each_element([this] { tree(); });
      } else if (key == "gbtree_model_param") {
        members([this](std::string_view name) {
          return read_field(name, learner_, kForestSettings);
        });
      } else {
        return read_field(key, learner_, kForestIntegers) ||
               read_field(key, learner_, kModelNumbers);
      }
      return true;
    });
    return true;
  }

  void tree() {
    tree_ = learner_.trees.size();
    Tree tree;
    members([&](std::string_view key) {
      if (key != "tree_param")
        return read_field(key, tree, kTreeIntegers) ||
               read_field(key, tree, kTreeNumbers);
      members([&](std::string_view name) {
        return read_field(name, tree, kTreeSettings);
      });
      return true;
    });
    const std::int64_t outputs = tree.outputs.value_or(1);
    learner_.trees.push_back({tree.features.value_or(0), outputs});
    if (outputs > 1 &&
        !(tree.leaf_weight.given && tree.gain.given && tree.cover.given)) {
      has_old_trees_ = true;
    } else if (tree.nodes && tree.features && tree.outputs) {
      check([&] { check_tree(tree); });
    }
    tree_.reset();
  }

  Reader in_;
  Learner learner_;
  std::optional<std::size_t> tree_;
  std::string problem_;
  bool has_old_trees_ = false;
};

// XGBoost says what is wrong with JSON, but it reads a number past the end.
bool is_cut_off(std::string_view json) {
  return json[json.find_last_not_of(kSpaces)] != '}';
}

template <typename Reader>
void check_as(std::string_view model) {
  std::string problem;
  try {
    problem = ModelCheck<Reader>{Reader{Input{model}}}.problem();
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
  if (!problem.empty())
    refuse(problem);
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
  } catch (const std::filesystem::filesystem_error&) {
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

Learner read_snapshot(std::string_view snapshot) {
  ModelCheck<UbjReader> check{UbjReader{Input{snapshot}}};
  check.problem();
  return check.result();
}

void check_model_file(const char* path) {
  const std::string model = contents(path);
  if (model.starts_with('{'))
    check_object(model);
}

}  // namespace xgbcompat::detail
