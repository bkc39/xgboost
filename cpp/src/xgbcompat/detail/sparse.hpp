#pragma once

#include <cstdint>
#include <string>

namespace xgbcompat {

constexpr std::uint64_t kInferBound = UINT64_MAX;

// CSR or CSC input.
struct SparseArrays {
  const std::uint64_t* indptr;
  std::uint64_t n_indptr;
  const std::uint32_t* indices;
  const float* values;
  std::uint64_t nnz;
};

struct SparseInterfaces {
  std::string indptr;
  std::string indices;
  std::string values;
};

// XGBoost checks none of a CSR or CSC input and follows it out of bounds, so
// this refuses it first.  Every index must be below `bound`, the value of the
// argument `bound_name`.
[[gnu::visibility("hidden")]] SparseInterfaces checked_interfaces(
    const SparseArrays& arrays, const char* bound_name, std::uint64_t bound);

}  // namespace xgbcompat
