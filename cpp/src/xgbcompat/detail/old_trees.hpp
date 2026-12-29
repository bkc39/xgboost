#pragma once

#include <string_view>

namespace xgbcompat::detail {

// XGBoost 3.5.0 reads fields of a tree with several outputs that older versions
// did not save, and reads through a null pointer if they are not there.  These
// throw for a model, or a snapshot of a booster, that has such a tree.  What
// they cannot read is left to XGBoost, which has the messages for it.
void refuse_old_trees(std::string_view model);
void refuse_old_trees_of_file(const char* path);

}  // namespace xgbcompat::detail
