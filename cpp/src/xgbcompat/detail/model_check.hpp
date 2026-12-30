#pragma once

#include <string_view>

#include "xgbcompat/detail/tree_check.hpp"

namespace xgbcompat::detail {

// These throw for a model, or a snapshot of a booster, that would end the
// process:
//
// - XGBoost allocates and copies as many bytes as a size in UBJSON says, and
//   reads nested values by recursion.
// - XGBoost 3.5.0 reads fields of a tree with several outputs that older
//   versions did not save, through a null pointer if they are not there.
// - XGBoost uses the numbers of nodes, features, categories, leaves, outputs
//   and iterations in a model as indices, and checks few of them.
// - XGBoost prints a model whose version it cannot read, and fails at that if
//   there is an array of doubles in it.
// - XGBoost does not look at the first byte of a model in memory, and reads
//   any nested value there.  A model is an object, so it begins with {.
//
// What they cannot judge is left to XGBoost, which has the messages for it: a
// file that is not a regular one, cannot be read or does not begin with {, and
// an object that is neither JSON nor UBJSON.
void check_model(std::string_view model);
void check_model_file(const char* path);

// The model of a snapshot that XGBoost has just made.
Learner read_snapshot(std::string_view snapshot);

}  // namespace xgbcompat::detail
