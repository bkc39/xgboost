#include "xgbcompat/detail/batch_source.hpp"

#include <exception>

#include "xgbcompat/detail/error.hpp"

namespace {

struct Iteration {
  xgbcompat::BatchSource& source;
  DMatrixHandle proxy;
  std::exception_ptr error;
};

}  // namespace

extern "C" {

static void reset_batches(DataIterHandle handle) {
  auto& iteration = *static_cast<Iteration*>(handle);
  try {
    iteration.source.reset();
  } catch (...) {
    iteration.error = std::current_exception();
  }
}

static int next_batch(DataIterHandle handle) {
  auto& iteration = *static_cast<Iteration*>(handle);
  if (iteration.error) {
    return 0;
  }
  try {
    return iteration.source.next(iteration.proxy) ? 1 : 0;
  } catch (...) {
    iteration.error = std::current_exception();
    return 0;
  }
}

}  // extern "C"

namespace xgbcompat {

DMatrixHandle create_quantile_dmatrix(BatchSource& source, DMatrixHandle proxy,
                                      DMatrixHandle ref, const char* config) {
  Iteration iteration{source, proxy, nullptr};
  DMatrixHandle out = nullptr;
  const int rc = XGQuantileDMatrixCreateFromCallback(
      &iteration, proxy, ref, reset_batches, next_batch, config, &out);
  if (iteration.error) {
    if (out) {
      XGDMatrixFree(out);
    }
    std::rethrow_exception(iteration.error);
  }
  check(rc, "XGQuantileDMatrixCreateFromCallback");
  return out;
}

}  // namespace xgbcompat
