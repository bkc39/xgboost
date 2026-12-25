#include "xgbcompat/detail/sparse.hpp"

#include <cstdint>
#include <string>

#include "xgbcompat/detail/array_interface.hpp"
#include "xgbcompat/detail/error.hpp"

namespace {

using xgbcompat::refuse;
using xgbcompat::SparseArrays;

std::string at(const char* name, std::uint64_t position, std::uint64_t value) {
  return std::string(name) + "[" + std::to_string(position) + "] is " +
         std::to_string(value);
}

void check_offsets(const SparseArrays& in) {
  if (in.n_indptr == 0) {
    refuse("indptr is empty");
  }
  std::uint64_t previous = in.indptr[0];
  if (previous != 0) {
    refuse(at("indptr", 0, previous) + ", not 0");
  }
  for (std::uint64_t i = 1; i < in.n_indptr; ++i) {
    const std::uint64_t offset = in.indptr[i];
    if (offset < previous) {
      refuse(at("indptr", i, offset) + ", but " +
             at("indptr", i - 1, previous));
    }
    previous = offset;
  }
  if (previous != in.nnz) {
    refuse(at("indptr", in.n_indptr - 1, previous) + ", but data has length " +
           std::to_string(in.nnz));
  }
}

void check_indices(const SparseArrays& in, const char* bound_name,
                   std::uint64_t bound) {
  for (std::uint64_t i = 0; i < in.nnz; ++i) {
    if (in.indices[i] >= bound) {
      refuse(at("indices", i, in.indices[i]) + ", but " + bound_name + " is " +
             std::to_string(bound));
    }
  }
}

}  // namespace

namespace xgbcompat {

SparseInterfaces checked_interfaces(const SparseArrays& arrays,
                                    const char* bound_name,
                                    std::uint64_t bound) {
  SparseInterfaces interfaces{
      array_interface("indptr", arrays.indptr, {arrays.n_indptr}),
      array_interface("indices", arrays.indices, {arrays.nnz}),
      array_interface("data", arrays.values, {arrays.nnz})};
  check_offsets(arrays);
  check_indices(arrays, bound_name, bound);
  return interfaces;
}

}  // namespace xgbcompat
