/* SPIR-V compute shaders to IR.
 *
 * Function calls are inlined.
 * Supported: workgroups of up to 1024 invocations; 32-bit int, uint, float and
 * bool scalars, vectors, matrices, structs and arrays; local variables; storage buffers at bindings 0..63 of
 * set 0 and push constants, with structs and arrays; the invocation and
 * workgroup ids; if, switch, loops, break, continue, return and functions; shared
 * variables, barriers and atomics. Anything else is reported as an error. */
#ifndef HSW_SPIRV_IR_H
#define HSW_SPIRV_IR_H

#include <stddef.h>
#include <stdint.h>
#include "ir.h"

/* Returns 0 on success. Otherwise error holds what was not supported. */
int spirv_to_ir(const uint32_t *words, size_t count, ir_program *out, char *error, size_t error_size);

#endif
