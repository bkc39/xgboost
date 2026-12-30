#pragma once

#include <xgboost/c_api.h>

namespace xgbcompat {

// Data for a quantile DMatrix, which XGBoost reads several times.
class BatchSource {
 public:
  BatchSource() = default;
  BatchSource(const BatchSource&) = delete;
  BatchSource& operator=(const BatchSource&) = delete;
  virtual ~BatchSource() = default;

  // The next batch is the first one again.
  virtual void reset() = 0;
  // Gives `proxy` the next batch; false when there are no more.
  virtual bool next(DMatrixHandle proxy) = 0;
};

// Rethrows what `source` throws once XGBoost has returned: XGBoost itself can
// only be told that there are no more batches.
[[gnu::visibility("hidden")]] DMatrixHandle create_quantile_dmatrix(
    BatchSource& source, DMatrixHandle proxy, DMatrixHandle ref,
    const char* config);

}  // namespace xgbcompat
