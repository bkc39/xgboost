#include "xgbcompat/detail/update_check.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/detail/model_check.hpp"
#include "xgbcompat/detail/tree_check.hpp"

namespace xgbcompat::detail {

namespace {

// Valid until the next call that uses the booster.
std::string_view snapshot(BoosterHandle booster) {
  bst_ulong size = 0;
  const char* bytes = nullptr;
  check(XGBoosterSerializeToBuffer(booster, &size, &bytes),
        "XGBoosterSerializeToBuffer");
  return {bytes, static_cast<std::size_t>(size)};
}

// XGBoost escapes the quotes in a string, so only the parameter matches.
bool has_vector_leaves(BoosterHandle booster) {
  bst_ulong size = 0;
  const char* config = nullptr;
  check(XGBoosterSaveJsonConfig(booster, &size, &config),
        "XGBoosterSaveJsonConfig");
  return std::string_view(config, size)
             .find(R"("multi_strategy":"multi_output_tree")") !=
         std::string_view::npos;
}

void check_trees(const Learner& before, const Learner& now,
                 bool vector_leaves) {
  const std::string trees = std::to_string(before.trees.size());
  const auto iteration = static_cast<std::size_t>(
      now.parallel_trees.value_or(1) * (vector_leaves ? 1 : outputs_of(now)));
  if (before.trees.size() % iteration != 0) {
    refuse("XGBoost cannot update the model: it has " + trees +
           " trees, but an iteration has " + std::to_string(iteration));
  }
  const std::int64_t features = now.features.value_or(0);
  const auto narrow = std::ranges::find_if(
      before.trees,
      [&](const TreeSize& tree) { return tree.features < features; });
  if (narrow != before.trees.end()) {
    refuse("XGBoost cannot update the model: tree " +
           std::to_string(narrow - before.trees.begin()) + " has " +
           std::to_string(narrow->features) + " features, but the model has " +
           std::to_string(features));
  }
}

}  // namespace

void set_params(BoosterHandle booster, std::string_view params,
                const std::function<void()>& set) {
  if (params.find("process_type") == std::string_view::npos) {
    set();
    return;
  }
  const std::string before{snapshot(booster)};
  set();
  try {
    const Learner now = read_snapshot(snapshot(booster));
    if (now.trees.empty())
      check_trees(read_snapshot(before), now, has_vector_leaves(booster));
  } catch (...) {
    check(XGBoosterUnserializeFromBuffer(booster, before.data(), before.size()),
          "XGBoosterUnserializeFromBuffer");
    throw;
  }
}

}  // namespace xgbcompat::detail
