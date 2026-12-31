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

int rounds_of(BoosterHandle booster) {
  int rounds = 0;
  check(XGBoosterBoostedRounds(booster, &rounds), "XGBoosterBoostedRounds");
  return rounds;
}

[[noreturn]] void refuse_update(const std::string& problem) {
  refuse("XGBoost cannot update the model: " + problem);
}

void check_rounds(const Learner& before, std::int64_t iteration) {
  const std::string trees = std::to_string(before.trees.size());
  if (static_cast<std::int64_t>(before.trees.size()) % iteration != 0) {
    refuse_update("it has " + trees + " trees, but an iteration has " +
                  std::to_string(iteration));
  }
  const auto& ends = before.iterations.values;
  for (std::size_t i = 1; i < ends.size(); ++i) {
    const std::int64_t size = ends[i] - ends[i - 1];
    if (size != iteration) {
      refuse_update("iteration " + std::to_string(i - 1) + " has " +
                    std::to_string(size) + " trees, but one of an update has " +
                    std::to_string(iteration));
    }
  }
}

void check_trees(BoosterHandle booster, const Learner& before) {
  if (before.tree_weights.size.value_or(0) != 0)
    refuse_update("dart gave its trees weights");
  // The snapshot of a booster that has kept the weights is an error.
  const Learner now = read_snapshot(snapshot(booster));
  const std::int64_t outputs = outputs_of(now);
  if (std::ranges::any_of(
          before.trees,
          [](const TreeSize& tree) { return tree.outputs > 1; }) ||
      (outputs > 1 && has_vector_leaves(booster))) {
    refuse_update(
        "a tree gives several outputs (multi_strategy is multi_output_tree)");
  }
  check_rounds(before, now.parallel_trees.value_or(1) * outputs);
  const std::int64_t features = now.features.value_or(0);
  const auto narrow = std::ranges::find_if(
      before.trees,
      [&](const TreeSize& tree) { return tree.features < features; });
  if (narrow != before.trees.end()) {
    refuse_update("tree " + std::to_string(narrow - before.trees.begin()) +
                  " has " + std::to_string(narrow->features) +
                  " features, but the model has " + std::to_string(features));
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
    const Learner model = read_snapshot(before);
    if (!model.trees.empty() && rounds_of(booster) == 0)
      check_trees(booster, model);
  } catch (...) {
    check(XGBoosterUnserializeFromBuffer(booster, before.data(), before.size()),
          "XGBoosterUnserializeFromBuffer");
    throw;
  }
}

}  // namespace xgbcompat::detail
