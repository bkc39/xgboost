#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump with every change to the exported functions, together with
 * `abi-version` in xgboost/private/native-library.rkt. */
#define XGB_ABI_VERSION 4

int xgb_abi_version(void);

/* NULL on failure; `xgb_last_error()` says why. */
const char* xgb_version(void);

const char* xgb_last_error(void);

/* Return XGBoost build information as a UTF-8 JSON string.
 *
 * Same size-then-fill contract as booster prediction/string APIs:
 *   0: success, `*out_len` bytes written into `out_buffer`
 *   1: error — call `xgb_last_error()`
 *   2: out_buffer too small; `*out_len` holds the required size */
int xgb_build_info(uint64_t buffer_capacity, char* out_buffer,
                   uint64_t* out_len);

/* Read and write XGBoost's process-global JSON configuration. */
int xgb_get_global_config(uint64_t buffer_capacity, char* out_buffer,
                          uint64_t* out_len);
int xgb_set_global_config(const char* config);

/* Queue XGBoost log lines in the shim instead of handing them to a foreign
 * callback, so no caller code runs during an XGBoost call.  XGBoost keeps a
 * log callback for each thread, so capture covers the thread that begins it
 * and, while it lasts, every other thread that calls `xgb_log_capture_thread`.
 * Each thread has its own queue.  `xgb_log_capture_end` restores the default
 * stderr sink and discards the queued lines, for all of them. */
int xgb_log_capture_begin(void);
int xgb_log_capture_thread(void);
int xgb_log_capture_end(void);

/* Move the log lines that the calling thread has queued into `out_buffer` as
 * NUL-separated UTF-8 strings, oldest first.
 *   0: `*out_count` lines (`*out_len` bytes) copied and dequeued; both are 0
 *      when nothing is queued
 *   2: out_buffer too small; `*out_len` holds the size needed for every
 *      queued line and nothing is dequeued */
int xgb_log_drain(uint64_t buffer_capacity, char* out_buffer, uint64_t* out_len,
                  uint64_t* out_count);

#ifdef __cplusplus
}
#endif
