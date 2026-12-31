/* IR to a Gen7.5 compute kernel, SIMD8 or SIMD16. */
#ifndef HSW_GEN75_CODEGEN_H
#define HSW_GEN75_CODEGEN_H

#include "../../compiler/ir.h"

#define GEN75_KERNEL_DWORDS ((IR_MAX * 16 + 48) * 4)
#define GEN75_MAX_THREADS   64      /* per workgroup */

/* Values that do not fit the registers go to scratch memory: this much per
 * hardware thread, and room for this many thread ids. */
#define GEN75_SCRATCH_BYTES 0x10000u
#define GEN75_SCRATCH_IDS   256u

/* For tests: if not 0, the registers available to values, to force spilling. */
extern unsigned gen75_test_registers;

/* Invocations per thread: 16 only for a workgroup too big for 64 threads of 8,
 * as it leaves room for half as many live values. */
static inline unsigned gen75_simd(const ir_program *p)
{
    return (uint64_t)ir_local(p, 0) * ir_local(p, 1) * ir_local(p, 2) > 8 * GEN75_MAX_THREADS ? 16 : 8;
}

/* A buffer as the kernel sees it: offset bytes from the general state base, a
 * multiple of 4, and its length (0: not bound). See ir.h about indices. */
typedef struct { uint32_t offset, dwords; } gen75_buffer;

/* Returns 0, or 1 if the program is empty or malformed. */
int gen75_compile(const ir_program *p, const gen75_buffer buffers[IR_BUFFERS],
                  uint32_t code[GEN75_KERNEL_DWORDS]);

#endif
