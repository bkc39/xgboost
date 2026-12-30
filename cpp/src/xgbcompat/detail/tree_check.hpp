#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xgbcompat::detail {

// What is wrong with the numbers of a model.
struct Damaged {
  std::string what;
};

// `whole` is false if a value is no integer, or this is no array.
struct Integers {
  bool given = false;
  bool whole = false;
  std::vector<std::int64_t> values;
};

// `size` is empty if a value is no number, or this is no array.
struct Numbers {
  bool given = false;
  std::optional<std::size_t> size;
};

template <typename Owner, typename Value>
struct Field {
  std::string_view name;
  Value Owner::* value;
};

using Setting = std::optional<std::int64_t>;

struct Tree {
  Setting nodes, features, outputs, deleted;
  Integers left, right, parent, split_index, default_left, split_type,
      category_node, category_start, category_count, category;
  Numbers condition, weight, gain, cover, leaf_weight;
};

inline constexpr std::array<Field<Tree, Setting>, 4> kTreeSettings{{
    {"num_nodes", &Tree::nodes},
    {"num_feature", &Tree::features},
    {"size_leaf_vector", &Tree::outputs},
    {"num_deleted", &Tree::deleted},
}};

inline constexpr std::array<Field<Tree, Integers>, 10> kTreeIntegers{{
    {"left_children", &Tree::left},
    {"right_children", &Tree::right},
    {"parents", &Tree::parent},
    {"split_indices", &Tree::split_index},
    {"default_left", &Tree::default_left},
    {"split_type", &Tree::split_type},
    {"categories_nodes", &Tree::category_node},
    {"categories_segments", &Tree::category_start},
    {"categories_sizes", &Tree::category_count},
    {"categories", &Tree::category},
}};

inline constexpr std::array<Field<Tree, Numbers>, 5> kTreeNumbers{{
    {"split_conditions", &Tree::condition},
    {"base_weights", &Tree::weight},
    {"loss_changes", &Tree::gain},
    {"sum_hessian", &Tree::cover},
    {"leaf_weights", &Tree::leaf_weight},
}};

struct TreeSize {
  std::int64_t features;
  std::int64_t outputs;
};

// The model of a learner, but for the nodes of its trees.
struct Learner {
  bool has_settings = false;
  bool has_model = false;
  bool has_trees = false;
  bool linear = false;
  Setting features, classes, targets, parallel_trees;
  std::vector<TreeSize> trees;
  Integers tree_info, iterations;
  Numbers old_tree_weights, tree_weights, weights;
};

inline constexpr std::array<Field<Learner, Setting>, 3> kLearnerSettings{{
    {"num_feature", &Learner::features},
    {"num_class", &Learner::classes},
    {"num_target", &Learner::targets},
}};

inline constexpr std::array<Field<Learner, Setting>, 1> kForestSettings{{
    {"num_parallel_tree", &Learner::parallel_trees},
}};

inline constexpr std::array<Field<Learner, Integers>, 2> kForestIntegers{{
    {"tree_info", &Learner::tree_info},
    {"iteration_indptr", &Learner::iterations},
}};

// XGBoost takes the weights of trees from here, rather than from the model.
inline constexpr std::array<Field<Learner, Numbers>, 1> kBoosterNumbers{{
    {"weight_drop", &Learner::old_tree_weights},
}};

inline constexpr std::array<Field<Learner, Numbers>, 2> kModelNumbers{{
    {"weight_drop", &Learner::tree_weights},
    {"weights", &Learner::weights},
}};

std::int64_t outputs_of(const Learner& learner);

// These throw `Damaged` if a number that XGBoost, or a walk of the trees, uses
// as an index is not one, or if a tree is not a tree.
void check_tree(const Tree& tree);
void check_learner(const Learner& learner);

}  // namespace xgbcompat::detail
