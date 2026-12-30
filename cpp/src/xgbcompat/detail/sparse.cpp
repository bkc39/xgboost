#include "xgbcompat/detail/sparse.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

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

bool rows_in_order(const SparseArrays& csr) {
  bool ascending = true;
  std::vector<std::uint32_t> row;
  for (std::uint64_t i = 1; i < csr.n_indptr; ++i) {
    const std::uint32_t* const begin = csr.indices + csr.indptr[i - 1];
    const std::uint32_t* const end = csr.indices + csr.indptr[i];
    if (std::adjacent_find(begin, end, std::greater_equal<>()) == end) {
      continue;
    }
    ascending = false;
    row.assign(begin, end);
    std::sort(row.begin(), row.end());
    const auto twice = std::adjacent_find(row.begin(), row.end());
    if (twice != row.end()) {
      refuse("row " + std::to_string(i - 1) + " has column " +
             std::to_string(*twice) + " twice");
    }
  }
  return ascending;
}

OwnedCsr with_rows_in_order(const SparseArrays& csr) {
  OwnedCsr out{{csr.indptr, csr.indptr + csr.n_indptr},
               std::vector<std::uint32_t>(csr.nnz),
               std::vector<float>(csr.nnz)};
  std::vector<std::uint64_t> order;
  for (std::uint64_t i = 1; i < csr.n_indptr; ++i) {
    const std::uint64_t begin = csr.indptr[i - 1];
    order.resize(csr.indptr[i] - begin);
    std::iota(order.begin(), order.end(), begin);
    std::sort(order.begin(), order.end(),
              [&](std::uint64_t a, std::uint64_t b) {
                return csr.indices[a] < csr.indices[b];
              });
    for (std::uint64_t k = 0; k < order.size(); ++k) {
      out.indices[begin + k] = csr.indices[order[k]];
      out.values[begin + k] = csr.values[order[k]];
    }
  }
  return out;
}

OwnedCsr csc_to_csr(const SparseArrays& csc, std::uint64_t nrow) {
  OwnedCsr out{std::vector<std::uint64_t>(nrow + 1),
               std::vector<std::uint32_t>(csc.nnz),
               std::vector<float>(csc.nnz)};
  for (std::uint64_t i = 0; i < csc.nnz; ++i) {
    ++out.indptr[csc.indices[i] + 1];
  }
  std::partial_sum(out.indptr.begin(), out.indptr.end(), out.indptr.begin());
  std::vector<std::uint64_t> next(out.indptr.begin(), out.indptr.end() - 1);
  for (std::uint64_t column = 0; column + 1 < csc.n_indptr; ++column) {
    for (std::uint64_t i = csc.indptr[column]; i < csc.indptr[column + 1];
         ++i) {
      const std::uint64_t position = next[csc.indices[i]]++;
      out.indices[position] = static_cast<std::uint32_t>(column);
      out.values[position] = csc.values[i];
    }
  }
  return out;
}

}  // namespace xgbcompat
