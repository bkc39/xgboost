#include "xgbcompat/detail/tree_check.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace xgbcompat::detail {

namespace {

constexpr std::int64_t kNone = -1;
constexpr std::int64_t kInt32Max = std::numeric_limits<std::int32_t>::max();

// XGBoost keeps categories in a float, which has all integers below this.
constexpr std::int64_t kCategoryLimit = std::int64_t{1} << 24;

template <typename... Parts>
[[noreturn]] void fail(const Parts&... parts) {
  std::string what;
  const auto add = [&](const auto& part) {
    if constexpr (requires { std::to_string(part); }) {
      what += std::to_string(part);
    } else {
      what += part;
    }
  };
  (add(parts), ...);
  throw Damaged{what};
}

bool within(std::int64_t value, std::int64_t size) {
  return 0 <= value && value < size;
}

std::int64_t size_of(const std::vector<std::int64_t>& values) {
  return static_cast<std::int64_t>(values.size());
}

std::int64_t size_of(const Integers& field, std::string_view name) {
  if (!field.given)
    fail("there is no ", name);
  if (!field.whole)
    fail(name, " is not a list of whole numbers");
  return size_of(field.values);
}

std::int64_t size_of(const Numbers& field, std::string_view name) {
  if (!field.given)
    fail("there is no ", name);
  if (!field.size)
    fail(name, " is not a list of numbers");
  return static_cast<std::int64_t>(*field.size);
}

class NodeCheck {
 public:
  explicit NodeCheck(const Tree& tree)
      : tree_(tree),
        nodes_(tree.nodes.value_or(0)),
        features_(tree.features.value_or(0)),
        outputs_(tree.outputs.value_or(1)) {}

  void run() {
    check_sizes();
    check_every_node();
    check_categories();
    check_branches();
  }

 private:
  [[nodiscard]] bool has_vector_leaves() const {
    return outputs_ > 1;
  }

  // XGBoost makes them for an old tree, but not for one with vector leaves.
  [[nodiscard]] bool needs_split_type() const {
    return tree_.split_type.given || has_vector_leaves();
  }

  void check_sizes() {
    if (nodes_ < 1)
      fail("it has ", nodes_, " nodes");
    for (const auto& [name, field] : kTreeIntegers) {
      if (!name.starts_with("categories") &&
          (field != &Tree::split_type || needs_split_type()))
        check_size(size_of(tree_.*field, name), name);
    }
    for (const auto& [name, field] : kTreeNumbers) {
      if (field == &Tree::leaf_weight) {
        check_leaf_weights();
      } else if (field == &Tree::weight && has_vector_leaves()) {
        const std::int64_t size = size_of(tree_.*field, name);
        if (size == 0 || size % nodes_ != 0)
          check_size(size, name);
      } else {
        check_size(size_of(tree_.*field, name), name);
      }
    }
  }

  void check_size(std::int64_t size, std::string_view name) const {
    if (size != nodes_)
      fail(name, " has ", size, " values, but the tree has ", nodes_, " nodes");
  }

  void check_leaf_weights() {
    if (!has_vector_leaves())
      return;
    const std::int64_t size = size_of(tree_.leaf_weight, "leaf_weights");
    if (size == 0 || size % outputs_ != 0)
      fail("leaf_weights has ", size, " values, but a leaf has ", outputs_);
    leaves_ = size / outputs_;
  }

  void check_every_node() {
    const std::int64_t above_root = tree_.parent.values.front();
    if (above_root != kNone && above_root != kInt32Max)
      fail("its root has parent ", above_root);
    for (std::size_t node = 0; node < tree_.left.values.size(); ++node) {
      if (node > 0 && !within(tree_.parent.values[node], nodes_))
        fail("node ", node, " has parent ", tree_.parent.values[node],
             ", but the tree has ", nodes_, " nodes");
      if (!within(tree_.split_index.values[node], kInt32Max + 1))
        fail("node ", node, " splits on feature ",
             tree_.split_index.values[node]);
      if (!within(tree_.default_left.values[node], 2))
        fail("node ", node, " has default_left ",
             tree_.default_left.values[node]);
      if (is_deleted(node)) {
        ++deleted_;
        if (tree_.left.values[node] != kNone)
          fail("node ", node, " is deleted, but it has children");
      }
    }
    const std::int64_t expected =
        tree_.deleted.value_or(has_vector_leaves() ? 0 : deleted_);
    if (deleted_ != expected)
      fail("it has ", deleted_, " deleted nodes, not ", expected);
  }

  // XGBoost marks a node that it pruned by a split on this feature.
  [[nodiscard]] bool is_deleted(std::size_t node) const {
    return tree_.split_index.values[node] == kInt32Max &&
           tree_.default_left.values[node] == 1;
  }

  void check_categories() const {
    if (!tree_.split_type.given)
      return;
    const auto& of_node = tree_.category_node.values;
    const std::int64_t size = size_of(tree_.category_node, "categories_nodes");
    if (size_of(tree_.category_start, "categories_segments") != size ||
        size_of(tree_.category_count, "categories_sizes") != size)
      fail("the lists of its categorical splits differ in length");
    std::size_t splits = 0;
    for (std::size_t node = 0; node < tree_.split_type.values.size(); ++node) {
      const std::int64_t type = tree_.split_type.values[node];
      if (!within(type, 2))
        fail("node ", node, " has split type ", type);
      const bool listed = splits < of_node.size() &&
                          of_node[splits] == static_cast<std::int64_t>(node);
      if (listed != (type == 1))
        fail("split_type and categories_nodes differ on node ", node);
      if (listed)
        check_segment(node, splits++);
    }
    if (splits != of_node.size())
      fail("categories_nodes has node ", of_node[splits],
           " out of order, or it is not in the tree");
    for (const std::int64_t category : tree_.category.values) {
      if (!within(category, kCategoryLimit))
        fail("it has category ", category);
    }
  }

  void check_segment(std::size_t node, std::size_t split) const {
    const std::int64_t start = tree_.category_start.values[split];
    const std::int64_t count = tree_.category_count.values[split];
    const std::int64_t size = size_of(tree_.category, "categories");
    if (!within(start, size) || count < 1 || count > size - start)
      fail("node ", node, " has ", count, " categories from ", start,
           ", but the tree has ", size);
  }

  void check_branches() const {
    std::int64_t reached = 0;
    std::vector<std::int64_t> waiting{0};
    while (!waiting.empty()) {
      const std::int64_t node = waiting.back();
      waiting.pop_back();
      ++reached;
      const auto at = static_cast<std::size_t>(node);
      const std::int64_t left = tree_.left.values[at];
      const std::int64_t right = tree_.right.values[at];
      if (is_deleted(at))
        fail("node ", node, " is deleted, but it is in a branch");
      if (left == kNone) {
        check_leaf(node, right);
        continue;
      }
      check_split(node, left, right);
      waiting.insert(waiting.end(), {right, left});
    }
    if (reached + deleted_ != nodes_)
      fail(nodes_ - deleted_ - reached, " of its ", nodes_,
           " nodes are in no branch");
  }

  void check_leaf(std::int64_t node, std::int64_t index) const {
    if (has_vector_leaves() && !within(index, leaves_))
      fail("node ", node, " is leaf ", index, ", but the tree has ", leaves_,
           " leaves");
  }

  // A node with the right parent is the child of no other node, and the root
  // has none, so a walk from the root ends.
  void check_split(std::int64_t node, std::int64_t left,
                   std::int64_t right) const {
    for (const std::int64_t child : {left, right}) {
      if (!within(child, nodes_))
        fail("node ", node, " has child ", child, ", but the tree has ", nodes_,
             " nodes");
      const std::int64_t parent =
          tree_.parent.values[static_cast<std::size_t>(child)];
      if (parent != node)
        fail("node ", node, " has child ", child, ", which has parent ",
             parent);
    }
    if (left == right)
      fail("node ", node, " has child ", left, " twice");
    const std::int64_t feature =
        tree_.split_index.values[static_cast<std::size_t>(node)];
    if (feature >= features_)
      fail("node ", node, " splits on feature ", feature, ", but the tree has ",
           features_, " features");
  }

  const Tree& tree_;
  std::int64_t nodes_;
  std::int64_t features_;
  std::int64_t outputs_;
  std::int64_t leaves_ = 0;
  std::int64_t deleted_ = 0;
};

void check_tree_sizes(const Learner& learner, std::int64_t features,
                      std::int64_t groups) {
  for (std::size_t i = 0; i < learner.trees.size(); ++i) {
    const TreeSize& tree = learner.trees[i];
    if (tree.features > features)
      fail("tree ", i, " has ", tree.features, " features, but the model has ",
           features);
    if (tree.outputs > groups)
      fail("tree ", i, " has ", tree.outputs, " outputs, but the model has ",
           groups);
  }
}

void check_tree_info(const Learner& learner, std::int64_t trees,
                     std::int64_t groups) {
  if (!learner.tree_info.given)
    return;  // XGBoost says so
  const std::int64_t size = size_of(learner.tree_info, "tree_info");
  if (size != trees)
    fail("tree_info has ", size, " values, but the model has ", trees,
         " trees");
  const auto& infos = learner.tree_info.values;
  const auto wrong = std::ranges::find_if_not(
      infos, [&](std::int64_t group) { return within(group, groups); });
  if (wrong != infos.end())
    fail("tree ", wrong - infos.begin(), " is of output ", *wrong,
         ", but the model has ", groups);
}

// The number of outputs may change from one iteration to the next, but XGBoost
// keeps num_parallel_tree while a model has trees.
void check_iterations(const Learner& learner, std::int64_t trees) {
  const std::int64_t parallel = learner.parallel_trees.value_or(1);
  if (parallel < 1)
    fail("num_parallel_tree is ", parallel);
  // XGBoost makes them for an old model, but without trees it reads the last of
  // none, out of bounds.
  if (!learner.iterations.given) {
    if (trees == 0)
      fail("there is no iteration_indptr, and it has no trees");
    if (trees % parallel != 0)
      fail("it has ", trees, " trees, but num_parallel_tree is ", parallel);
    return;
  }
  const auto& ends = learner.iterations.values;
  size_of(learner.iterations, "iteration_indptr");
  if (ends.empty())
    fail("iteration_indptr is empty");
  if (ends.front() != 0 || ends.back() != trees ||
      !std::ranges::is_sorted(ends))
    fail("iteration_indptr does not go up from 0 to the ", trees, " trees");
  for (std::size_t i = 1; i < ends.size(); ++i) {
    const std::int64_t size = ends[i] - ends[i - 1];
    if (size % parallel != 0)
      fail("iteration ", i - 1, " has ", size,
           " trees, but num_parallel_tree is ", parallel);
  }
}

void check_tree_weights(const Numbers& weights, std::int64_t trees) {
  if (!weights.given)
    return;
  const std::int64_t size = size_of(weights, "weight_drop");
  if (size != 0 && size != trees)
    fail("weight_drop has ", size, " values, but the model has ", trees,
         " trees");
}

void check_forest(const Learner& learner, std::int64_t features,
                  std::int64_t groups) {
  const auto trees = static_cast<std::int64_t>(learner.trees.size());
  check_tree_sizes(learner, features, groups);
  check_tree_info(learner, trees, groups);
  check_iterations(learner, trees);
  check_tree_weights(learner.tree_weights, trees);
  check_tree_weights(learner.old_tree_weights, trees);
}

void check_linear(const Learner& learner, std::int64_t features,
                  std::int64_t groups) {
  const auto size =
      static_cast<std::uint64_t>(size_of(learner.weights, "weights"));
  const std::uint64_t expected = (static_cast<std::uint64_t>(features) + 1) *
                                 static_cast<std::uint64_t>(groups);
  if (size != 0 && size != expected)
    fail("weights has ", size, " values, but the model needs ", expected);
}

}  // namespace

void check_tree(const Tree& tree) {
  NodeCheck{tree}.run();
}

std::int64_t outputs_of(const Learner& learner) {
  return std::max({std::int64_t{1}, learner.classes.value_or(0),
                   learner.targets.value_or(1)});
}

void check_learner(const Learner& learner) {
  if (!learner.has_settings || !learner.has_model)
    return;  // XGBoost says so
  const std::int64_t features = learner.features.value_or(0);
  const std::int64_t groups = outputs_of(learner);
  if (learner.linear) {
    check_linear(learner, features, groups);
  } else if (learner.has_trees) {
    check_forest(learner, features, groups);
  }
}

}  // namespace xgbcompat::detail
