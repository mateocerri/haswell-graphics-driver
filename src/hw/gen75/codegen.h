/* IR to a Gen7.5 SIMD8 compute kernel that stores one dword per invocation. */
#ifndef HSW_GEN75_CODEGEN_H
#define HSW_GEN75_CODEGEN_H

#include "../../compiler/ir.h"

#define GEN75_KERNEL_DWORDS ((IR_MAX * 8 + 16) * 4)

/* The offsets locate the input and output buffers relative to the general state
 * base, both 1 KB aligned. Returns 0, or 1 if the program is empty or
 * malformed. */
int gen75_compile(const ir_program *p, uint32_t in_offset, uint32_t out_offset,
                  uint32_t code[GEN75_KERNEL_DWORDS]);

#endif
