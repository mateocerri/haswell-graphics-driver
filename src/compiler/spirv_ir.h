/* SPIR-V compute shaders to IR.
 *
 * Supported: workgroups of up to 512 invocations; 32-bit int, uint, float and bool scalars; local
 * variables; a read-only storage buffer at binding 0 and a write-only one at
 * binding 1, each a single uint/int/float array; the invocation and workgroup ids;
 * if/else, loops and break. Anything else is reported as an error. */
#ifndef HSW_SPIRV_IR_H
#define HSW_SPIRV_IR_H

#include <stddef.h>
#include <stdint.h>
#include "ir.h"

/* Returns 0 on success. Otherwise error holds what was not supported. */
int spirv_to_ir(const uint32_t *words, size_t count, ir_program *out, char *error, size_t error_size);

#endif
