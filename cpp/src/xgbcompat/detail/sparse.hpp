#pragma once

#include <cstdint>

namespace xgbcompat {

constexpr std::uint64_t kInferBound = UINT64_MAX;

// XGBoost checks none of a CSR or CSC input and follows it out of bounds, so
// this refuses it first: sets g_last_error to "invalid argument: ..." and
// throws.  All three arguments are array interfaces; every index must be below
// `bound`, the value of the argument `bound_name`.
[[gnu::visibility("hidden")]] void check_sparse(const char* indptr,
                                                const char* indices,
                                                const char* data,
                                                const char* bound_name,
                                                std::uint64_t bound);

}  // namespace xgbcompat
