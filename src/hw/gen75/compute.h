/* Compute dispatch on Gen7.5. So far one built-in kernel:
 * out[id] = id * 3 + add, with a local size of 8 (SIMD8). */
#ifndef HSW_GEN75_COMPUTE_H
#define HSW_GEN75_COMPUTE_H

#include "../../kmt/hsw_kmt.h"

#define GEN75_LOCAL_SIZE 8
#define GEN75_MAX_GROUPS 8192

typedef struct {
    hsw_device *dev;
    hsw_bo bo;                  /* shader, thread state and output */
    UINT32 *batch;
    UINT32 *out;                /* GEN75_MAX_GROUPS * GEN75_LOCAL_SIZE dwords */
} gen75_compute;

int gen75_compute_init(gen75_compute *c, hsw_device *dev);

/* Runs groups thread groups and waits for the GPU. */
int gen75_dispatch(gen75_compute *c, UINT groups, UINT32 add);

#endif
