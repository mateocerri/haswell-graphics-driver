/* Compute dispatch on Gen7.5, running an IR program compiled for SIMD8. */
#ifndef HSW_GEN75_COMPUTE_H
#define HSW_GEN75_COMPUTE_H

#include "../../kmt/hsw_kmt.h"
#include "codegen.h"

#define GEN75_LOCAL_SIZE 8          /* of gen75_dispatch's callers */
#define GEN75_MAX_GROUPS 8192

typedef struct {
    hsw_device *dev;
    hsw_bo bo;                  /* shader, thread state and output */
    UINT32 *batch;
    UINT32 *out;                /* GEN75_MAX_GROUPS * GEN75_LOCAL_SIZE dwords */
    UINT32 *in;                 /* IR_INPUT_DWORDS dwords, read by IR_LOAD */
} gen75_compute;

int gen75_compute_init(gen75_compute *c, hsw_device *dev);

/* Runs a grid of workgroups (at most 65535 each way) and waits for the GPU,
 * with the given buffers. */
int gen75_run(gen75_compute *c, const UINT groups[3], const ir_program *program,
              const gen75_buffer buffers[IR_BUFFERS]);

/* One row of groups, with the buffers at c->in and c->out. */
int gen75_dispatch(gen75_compute *c, UINT groups, const ir_program *program);

#endif
