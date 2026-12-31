/* The shader intermediate representation, shared by future front ends and the
 * hardware backend. So far: straight-line 32-bit integer code in SSA form. Each
 * instruction defines one value, named by its index. */
#ifndef HSW_IR_H
#define HSW_IR_H

#include <stdint.h>

#define IR_MAX 64

typedef enum {
    IR_ID,          /* global invocation index */
    IR_CONST,       /* imm */
    IR_ADD, IR_AND, IR_OR, IR_XOR,
    IR_SHL, IR_SHR  /* shift by the low 5 bits of b; SHR is logical */
} ir_op;

typedef struct { ir_op op; int a, b; uint32_t imm; } ir_inst;

/* The result of a program is its last value. */
typedef struct { ir_inst inst[IR_MAX]; int count; } ir_program;

static inline int ir_operands(ir_op op) { return op <= IR_CONST ? 0 : 2; }

static inline int ir_emit(ir_program *p, ir_op op, int a, int b, uint32_t imm)
{
    ir_inst i = { op, a, b, imm };
    if (p->count >= IR_MAX) return -1;
    p->inst[p->count] = i;
    return p->count++;
}

/* Reference interpreter, used to check what the hardware computes. */
static inline uint32_t ir_eval(const ir_program *p, uint32_t id)
{
    uint32_t v[IR_MAX] = { 0 };
    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        uint32_t a = ir_operands(i->op) ? v[i->a] : 0, b = ir_operands(i->op) ? v[i->b] : 0;
        switch (i->op) {
        case IR_ID:    v[n] = id; break;
        case IR_CONST: v[n] = i->imm; break;
        case IR_ADD:   v[n] = a + b; break;
        case IR_AND:   v[n] = a & b; break;
        case IR_OR:    v[n] = a | b; break;
        case IR_XOR:   v[n] = a ^ b; break;
        case IR_SHL:   v[n] = a << (b & 31); break;
        case IR_SHR:   v[n] = a >> (b & 31); break;
        }
    }
    return p->count ? v[p->count - 1] : 0;
}

#endif
