/* A library that leaves the file $STUB_MARK when it is loaded. As libcuda.so.1
   it answers the probe with the values it is compiled with, and with ABI as a
   libxgbcompat of that version. */
#include <stdio.h>
#include <stdlib.h>

#ifndef INIT
#define INIT 0
#endif
#ifndef VERSION
#define VERSION 12080
#endif
#ifndef COUNT
#define COUNT 1
#endif
#ifndef QUERY
#define QUERY 0
#endif

#ifdef ABI
int xgb_abi_version(void) {
  return ABI;
}
#endif

__attribute__((constructor)) static void leave_mark(void) {
  const char *path = getenv("STUB_MARK");
  FILE *mark = path ? fopen(path, "w") : NULL;
  if (mark) fclose(mark);
}

int cuInit(unsigned int flags) {
  (void)flags;
  return INIT;
}

int cuDriverGetVersion(int *version) {
  *version = VERSION;
  return QUERY;
}

int cuDeviceGetCount(int *count) {
  *count = COUNT;
  return 0;
}
