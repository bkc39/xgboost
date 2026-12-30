#pragma once

#include <xgboost/c_api.h>

#include <functional>
#include <string_view>

namespace xgbcompat::detail {

// Calls `set`, which gives the booster the parameters in `params`.
//
// process_type=update makes a booster take its trees, an iteration at a time,
// to change them.  XGBoost 3.5.0 ends the process if the last iteration has too
// few, or if a tree has fewer features than the data, which a model that is
// sound may have after training with other parameters or data.  This throws for
// such a model, and leaves the booster as it was.
void set_params(BoosterHandle booster, std::string_view params,
                const std::function<void()>& set);

}  // namespace xgbcompat::detail
