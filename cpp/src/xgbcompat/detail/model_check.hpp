#pragma once

#include <string_view>

namespace xgbcompat::detail {

// These throw for a model, or a snapshot of a booster, that would end the
// process:
//
// - XGBoost allocates and copies as many bytes as a size in UBJSON says, and
//   reads nested values by recursion.
// - XGBoost 3.5.0 reads fields of a tree with several outputs that older
//   versions did not save, through a null pointer if they are not there.
//
// What they cannot judge is left to XGBoost, which has the messages for it: a
// file that is not a regular one or cannot be read, and what is neither JSON
// nor UBJSON.
void check_model(std::string_view model);
void check_model_file(const char* path);

}  // namespace xgbcompat::detail
