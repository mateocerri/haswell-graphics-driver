/* IR to a Gen7.5 SIMD8 compute kernel that stores one dword per invocation. */
#ifndef HSW_GEN75_CODEGEN_H
#define HSW_GEN75_CODEGEN_H

#include "../../compiler/ir.h"

#define GEN75_KERNEL_DWORDS ((IR_MAX * 8 + 32) * 4)
#define GEN75_SIMD          8
#define GEN75_MAX_THREADS   64      /* per workgroup */

/* A buffer as the kernel sees it: offset bytes from the general state base, a
 * multiple of 4, and its length. An index outside it is wrapped if the length
 * is a power of two and otherwise clamped to the last element. */
typedef struct { uint32_t offset, dwords; } gen75_buffer;

/* Returns 0, or 1 if the program is empty or malformed. */
int gen75_compile(const ir_program *p, gen75_buffer in, gen75_buffer out,
                  uint32_t code[GEN75_KERNEL_DWORDS]);

#endif
