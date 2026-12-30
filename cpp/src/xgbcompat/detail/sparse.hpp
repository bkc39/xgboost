#pragma once

#include <cstdint>
#include <string>
#include <vector>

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

struct OwnedCsr {
  std::vector<std::uint64_t> indptr;
  std::vector<std::uint32_t> indices;
  std::vector<float> values;

  [[nodiscard]] SparseArrays arrays() const {
    return {indptr.data(), indptr.size(), indices.data(), values.data(),
            values.size()};
  }
};

// These take arrays that `checked_interfaces` has accepted.
//
// Whether the columns of each row are in ascending order.  Refuses a column
// that a row has twice.
[[gnu::visibility("hidden")]] bool rows_in_order(const SparseArrays& csr);
[[gnu::visibility("hidden")]] OwnedCsr with_rows_in_order(
    const SparseArrays& csr);
// The rows of the result are in order.
[[gnu::visibility("hidden")]] OwnedCsr csc_to_csr(const SparseArrays& csc,
                                                  std::uint64_t nrow);

}  // namespace xgbcompat
