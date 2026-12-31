#pragma once

#include <xgboost/c_api.h>

#include <functional>
#include <string_view>

namespace xgbcompat::detail {

// Calls `set`, which gives the booster the parameters in `params`.
//
// process_type=update makes a booster take its trees, an iteration at a time,
// to change them.  XGBoost 3.5.0 ends the process if the last iteration has too
// few, or if a tree has fewer features than the data, and gives a tree to the
// wrong output if the iterations differ.  A sound model may be such a one after
// training with other parameters or data.  It has no update for trees with
// several outputs, or with the weights of dart.  This throws for these models,
// and leaves the booster as it was.
void set_params(BoosterHandle booster, std::string_view params,
                const std::function<void()>& set);

}  // namespace xgbcompat::detail
